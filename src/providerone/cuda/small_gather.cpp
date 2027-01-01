// The small all-gather / all-reduce communicator (pybind module): mailbox allocation, CUDA IPC mapping, route
// validation and stream joins around the kernels of small_gather.cu (protocol, ordering and progress argument in its
// header comment), launched through small_gather_launch.h.
#include <torch/extension.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "small_gather_launch.h"

namespace {

using namespace providerone::small_gather;


void check(cudaError_t status, const char* what) {
  TORCH_CHECK(status == cudaSuccess, "small all-gather ", what, ": ", cudaGetErrorString(status));
}

class SmallGather {
 public:
  SmallGather(int64_t rank, int64_t world, int64_t capacity_bytes) {
    TORCH_CHECK(world >= 2 && world <= kMaxWorld && rank >= 0 && rank < world, "small all-gather requires 2..8 ranks");
    TORCH_CHECK(capacity_bytes > 0 && capacity_bytes % 8 == 0 && capacity_bytes <= kMaxCapacityBytes,
                "small all-gather capacity must be a positive multiple of 8 bytes up to ", kMaxCapacityBytes);
    rank_ = int(rank);
    world_ = int(world);
    capacity_lines_ = capacity_bytes / 8;
    for (auto& peer : mailbox_) peer = nullptr;
    try {
      allocate();
    } catch (...) {
      try {
        release();
      } catch (...) {
      }
      throw;  // The allocation failure is primary.
    }
    mailbox_[rank_] = reinterpret_cast<uint4*>(own_);
  }

  void allocate() {
    check(cudaGetDevice(&device_), "device query");
    mailbox_bytes_ = size_t(2) * world_ * capacity_lines_ * sizeof(uint4);
    check(cudaMalloc(&own_, mailbox_bytes_), "mailbox allocation");
    check(cudaMalloc(&state_, 2 * sizeof(uint32_t)), "state allocation");
    check(cudaHostAlloc(&abort_host_, sizeof(int), cudaHostAllocMapped), "abort flag allocation");
    *abort_host_ = 0;
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&abort_device_), abort_host_, 0), "abort flag mapping");
    check(cudaMemset(own_, 0, mailbox_bytes_), "mailbox clear");
    check(cudaMemset(state_, 0, 2 * sizeof(uint32_t)), "state clear");
    check(cudaEventCreateWithFlags(&tail_, cudaEventDisableTiming), "event creation");
    check(cudaDeviceSynchronize(), "initial clear");  // Zeroed before the handle can be published.
    int per_sm = 0, sms = 0;
    check(occupancy(Kernel::kGather, &per_sm), "occupancy");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_), "SM count");
    // At most half the device's resident blocks per launch (header: two
    // communicators stay co-resident). At the 256 KiB ceiling a row needs 128
    // blocks; fewer only loop more lines per thread.
    row_blocks_ = std::max(1, per_sm * sms / (2 * world_));
    check(occupancy(Kernel::kAllreduce, &per_sm), "occupancy");
    reduce_row_blocks_ = std::max(1, per_sm * sms / (2 * (world_ + 2)));
  }
  ~SmallGather() {
    try {
      release();  // The Python owner calls release() explicitly and reports its failure.
    } catch (...) {
    }
  }

  py::bytes handle() const {
    cudaIpcMemHandle_t value;
    check(cudaIpcGetMemHandle(&value, own_), "IPC export");
    return py::bytes(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  std::string pci_bus_id() const {
    char text[64] = {0};
    check(cudaDeviceGetPCIBusId(text, sizeof(text), device_), "PCI bus query");
    return text;
  }

  // handles[r] for every destination this rank writes; forward[k * world + s] relays
  // lines of source s whose index % kSplit == k.
  // incoming: sources whose own lines this rank receives directly (row order only).
  void connect(const std::vector<py::bytes>& handles, int64_t direct, int64_t incoming,
               const std::vector<int64_t>& forward) {
    TORCH_CHECK(!connected_ && int(handles.size()) == world_ && int(forward.size()) == kSplit * world_,
                "small all-gather connects once with one handle and route per rank");
    const uint32_t all = (1u << world_) - 1u, self = 1u << rank_;
    uint32_t targets = uint32_t(direct);
    TORCH_CHECK(direct >= 0 && (targets & ~all) == 0 && (targets & self) == 0, "invalid direct route");
    for (int k = 0; k < kSplit; ++k) {
      for (int source = 0; source < world_; ++source) {
        const int64_t raw = forward[k * world_ + source];
        const uint32_t out = uint32_t(raw);
        TORCH_CHECK(raw >= 0 && (out & ~all) == 0 && (out & self) == 0 && (out >> source & 1u) == 0 &&
                        (source != rank_ || out == 0),
                    "invalid relay route");
        forward_[k][source] = out;
        targets |= out;
      }
    }
    direct_ = uint32_t(direct);
    int row = 0;
    order_[row++] = rank_;
    for (int pass = 0; pass < 2; ++pass)
      for (int source = 0; source < world_; ++source)
        if (source != rank_ && bool(incoming >> source & 1) == (pass == 0)) order_[row++] = source;
    for (int peer = 0; peer < world_; ++peer) {
      if (!(targets >> peer & 1u)) continue;
      const std::string raw = handles[peer];
      TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "IPC handle size mismatch");
      cudaIpcMemHandle_t value;
      std::memcpy(&value, raw.data(), sizeof(value));
      void* mapped = nullptr;
      check(cudaIpcOpenMemHandle(&mapped, value, cudaIpcMemLazyEnablePeerAccess), "IPC open");
      mailbox_[peer] = reinterpret_cast<uint4*>(mapped);
      opened_.push_back(mapped);
    }
    connected_ = true;
  }

  void gather(int64_t send, int64_t recv, int64_t bytes, int64_t stream_value) {
    TORCH_CHECK(connected_ && !released_, "small all-gather is not connected");
    TORCH_CHECK(bytes > 0 && (bytes + 7) / 8 <= capacity_lines_, "small all-gather payload exceeds its capacity");
    auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    const auto capture = join_stream(stream);
    Params p{};
    p.send = reinterpret_cast<const unsigned char*>(send);
    p.recv = reinterpret_cast<unsigned char*>(recv);
    p.bytes = bytes;
    p.lines = (bytes + 7) / 8;
    fill_base_params(p);
    const long long blocks = std::min<long long>((p.lines + kThreads - 1) / kThreads, row_blocks_);
    record_launch_tail(launch_gather(p, unsigned(blocks), unsigned(world_), stream), stream, capture);
  }


  // via[k * world + j]: relay of this rank's residue-k phase-1 lines to owner j (-1: NVLink neighbour or self);
  // ordinal[s * world + j]: transit region of the pair (s, j) on its relays (-1: neighbours). Identical on
  // every rank (computed from the gather routes); `regions` = transit regions per slot.
  void connect_reduce(const std::vector<int64_t>& via, const std::vector<int64_t>& ordinal, int64_t regions) {
    TORCH_CHECK(connected_ && !reduce_connected_ && int(via.size()) == kSplit * world_
                    && int(ordinal.size()) == world_ * world_ && regions >= 0 && regions < world_,
                "small all-reduce connects once after the gather with one route table per rank");
    for (int k = 0; k < kSplit; ++k)
      for (int j = 0; j < world_; ++j) {
        const int64_t relay = via[k * world_ + j];
        TORCH_CHECK(relay >= -1 && relay < world_ && relay != rank_ && (relay < 0 || mailbox_[relay] != nullptr)
                        && (relay >= 0 || j == rank_ || mailbox_[j] != nullptr),
                    "invalid all-reduce relay");
        via_[k][j] = int(relay);
      }
    for (int a = 0; a < world_ * world_; ++a) {
      TORCH_CHECK(ordinal[a] >= -1 && ordinal[a] < regions, "invalid all-reduce transit region");
      ordinal_[a / world_][a % world_] = int(ordinal[a]);
    }
    regions_ = int(regions);
    reduce_connected_ = true;
  }

  // Enables allreduce_hier (small_gather.cu: hier_allreduce_kernel) once the caller has checked the topology:
  // each half {0..h-1}, {h..2h-1} fully NVLink-connected and rank i linked to (i + h) % world. Requires every
  // half-member and the partner mapped (all are direct neighbours after connect).
  void connect_hier() {
    TORCH_CHECK(connected_ && !hier_connected_ && world_ % 2 == 0, "hierarchical all-reduce connects once after "
                "the gather on an even world");
    const int half = world_ / 2, first = rank_ - rank_ % half;
    for (int j = 0; j < half; ++j)
      TORCH_CHECK(mailbox_[first + j] != nullptr, "hierarchical all-reduce: half-member ", first + j, " unmapped");
    TORCH_CHECK(mailbox_[(rank_ + half) % world_] != nullptr, "hierarchical all-reduce: partner unmapped");
    int per_sm = 0, sms = 0;
    check(occupancy(Kernel::kHier, &per_sm), "occupancy");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_), "SM count");
    hier_blocks_ = std::max(1, per_sm * sms / 2);  // half the resident blocks (header: two communicators)
    hier_connected_ = true;
  }

  // Lines one slot needs for a [rows, dims] hierarchical all-reduce (0 when the shape is outside it): the part
  // dims / (world / 2) must hold whole FP16 stage-3 lines (a multiple of 4 columns).
  long long hier_lines(int64_t rows, int64_t dims, bool f32) const {
    if (!hier_connected_ || rows <= 0 || dims <= 0 || dims % (2 * world_) != 0) return 0;
    const long long part = dims / (world_ / 2);
    const long long lines = rows * part / 2, need = lines + (f32 ? lines : lines / 2);
    return need <= capacity_lines_ ? need : 0;
  }

  // send: FP32 [rows, dims] partials; recv: FP16 (f32: FP32) [rows, dims] sums associated
  // (half 0 in member order) + (half 1 in member order). addend (non-zero): send and addend are FP16 [rows, dims]
  // rows (4-byte aligned) whose FP32 sums are the partials. Caller checked hier_lines.
  void allreduce_hier(int64_t send, int64_t recv, int64_t rows, int64_t dims, int64_t stream_value, bool f32,
                      int64_t addend) {
    TORCH_CHECK(connected_ && !released_ && hier_lines(rows, dims, f32) > 0,
                "hierarchical all-reduce shape is not admitted");
    auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    const auto capture = join_stream(stream);
    HierParams q{};
    fill_base_params(q.base);
    q.send = reinterpret_cast<const void*>(send);
    q.addend = reinterpret_cast<const __half*>(addend);
    q.recv = reinterpret_cast<void*>(recv);
    q.f32 = f32;
    q.dims = int(dims);
    q.part = int(dims / (world_ / 2));
    q.lines = rows * q.part / 2;
    const long long blocks = std::min<long long>((q.lines + kThreads - 1) / kThreads, hier_blocks_);
    record_launch_tail(launch_hier(q, unsigned(blocks), stream), stream, capture);
  }

  // Mailbox of gather128_kernel's lines for up to `bytes` per rank, after connect: `bytes` counts whole lines, and a row of
  // a gather starts a line of its own. Returns this rank's IPC handle; connect_gather128 maps every rank it writes to.
  py::bytes open_gather128(int64_t bytes) {
    TORCH_CHECK(connected_ && g128_own_ == nullptr && bytes > 0 && bytes <= kMaxBulkBytes,
                "the 128-byte-line gather opens once after connect with up to ", kMaxBulkBytes, " bytes");
    g128_slot_ = (bytes + kLinePayload - 1) / kLinePayload;
    const size_t lines = size_t(2) * world_ * g128_slot_, total = lines * kLineBytes + 2 * sizeof(uint64_t);
    check(cudaMalloc(&g128_own_, total), "128-byte-line gather mailbox allocation");
    check(cudaMemset(g128_own_, 0, total), "128-byte-line gather mailbox clear");
    check(cudaDeviceSynchronize(), "128-byte-line gather mailbox clear");  // Zeroed before the handle is published.
    g128_box_[rank_] = reinterpret_cast<unsigned char*>(g128_own_);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(g128_own_) % kLineBytes == 0, "128-byte-line gather mailbox alignment");
    g128_state_ = reinterpret_cast<uint64_t*>(g128_box_[rank_] + lines * kLineBytes);
    cudaIpcMemHandle_t value;
    check(cudaIpcGetMemHandle(&value, g128_own_), "128-byte-line gather IPC export");
    return py::bytes(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  void connect_gather128(const std::vector<py::bytes>& handles) {
    TORCH_CHECK(g128_own_ != nullptr && !g128_connected_ && int(handles.size()) == world_,
                "the 128-byte-line gather connects once after open_gather128 with one handle per rank");
    map_peers(handles, g128_box_, [&](int peer) { return mailbox_[peer] != nullptr; });
    int per_sm = 0, sms = 0;
    check(occupancy(Kernel::kGather128, &per_sm), "occupancy");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_), "SM count");
    g128_row_blocks_ = std::max(1, per_sm * sms / (2 * world_));  // half the resident blocks (header: two communicators)
    g128_connected_ = true;
  }

  // Lines a rank sends at most of `rows` rows of row_bytes, 0 where gather128 does not take them.
  int64_t gather128_lines(int64_t rows, int64_t row_bytes) const {
    if (!g128_connected_ || rows <= 0 || rows > kMaxGatherRows || row_bytes <= 0 || row_bytes % 8 != 0
        || row_bytes > g128_slot_ * kLinePayload)
      return 0;
    const int64_t lines = rows * ((row_bytes + kLinePayload - 1) / kLinePayload);
    return lines <= g128_slot_ ? lines : 0;
  }

  // Every rank's [rows][row_bytes] into recv [world][rows][row_bytes], 8-byte aligned; send may be this rank's part of
  // recv. used: 0, or INT32 [rows], the same on every rank: only the first used[r] bytes (a multiple of 8) of each row r
  // are sent, and recv's others stay as they are. Caller checked gather128_lines.
  void gather128(int64_t send, int64_t recv, int64_t rows, int64_t row_bytes, int64_t used, int64_t stream_value) {
    const int64_t lines = gather128_lines(rows, row_bytes);
    TORCH_CHECK(!released_ && lines > 0 && send % 8 == 0 && recv % 8 == 0 && used % 4 == 0,
                "128-byte-line gather shape or alignment is not admitted");
    auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    const auto capture = join_stream(stream);
    Gather128Params p = gather128_routes();
    p.send = reinterpret_cast<const unsigned char*>(send);
    p.recv = reinterpret_cast<unsigned char*>(recv);
    p.used = reinterpret_cast<const int*>(used);
    p.rows = int(rows);
    p.row_bytes = int(row_bytes);
    const long long blocks = std::min<long long>((lines + kThreads / 8 - 1) / (kThreads / 8), g128_row_blocks_);
    record_launch_tail(launch_gather128(p, unsigned(blocks), stream), stream, capture);
  }

  // The mailbox, its state and its routes for a kernel of another module that makes a gather's exchange itself
  // (sm70/ds41_indexer.cu): one generation, at most gather128_slot() lines of 128 bytes in a slot, a line from every rank to
  // every other, and the generation completed at its end. Its launch goes between begin(stream) and finish(stream, begin's
  // result).
  py::bytes gather128_call() const {
    TORCH_CHECK(g128_connected_ && !released_, "the 128-byte-line gather is not connected");
    const Gather128Params p = gather128_routes();
    return py::bytes(reinterpret_cast<const char*>(&p), sizeof(p));
  }
  int64_t gather128_slot() const { return g128_connected_ ? g128_slot_ : 0; }

  // A mailbox of 2 x `lines` zeroed 128-byte lines among the half-members, after connect_hier, for a kernel of another module
  // (sm70/ds41_query.cu) with a generation of its own: half128_call() has its parameters. Such a kernel's launch goes between
  // begin(stream) and finish(stream, begin's result).
  py::bytes open_half128(int64_t lines) {
    TORCH_CHECK(hier_connected_ && half128_own_ == nullptr && lines > 0 && lines <= kMaxBulkBytes / kLineBytes,
                "the half's 128-byte-line mailbox opens once after connect_hier with up to ", kMaxBulkBytes, " bytes");
    half128_slot_ = lines;
    const size_t bytes = size_t(2) * lines * kLineBytes, total = bytes + sizeof(uint64_t);
    check(cudaMalloc(&half128_own_, total), "half mailbox allocation");
    check(cudaMemset(half128_own_, 0, total), "half mailbox clear");
    check(cudaDeviceSynchronize(), "half mailbox clear");  // Zeroed before the handle is published.
    half128_box_[rank_] = reinterpret_cast<unsigned char*>(half128_own_);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(half128_own_) % kLineBytes == 0, "half mailbox alignment");
    half128_state_ = reinterpret_cast<uint64_t*>(half128_box_[rank_] + bytes);
    cudaIpcMemHandle_t value;
    check(cudaIpcGetMemHandle(&value, half128_own_), "half mailbox IPC export");
    return py::bytes(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  void connect_half128(const std::vector<py::bytes>& handles) {
    TORCH_CHECK(half128_own_ != nullptr && !half128_connected_ && int(handles.size()) == world_,
                "the half's 128-byte-line mailbox connects once after open_half128 with one handle per rank");
    map_peers(handles, half128_box_, [&](int peer) { return peer / (world_ / 2) == rank_ / (world_ / 2); });
    half128_connected_ = true;
  }

  int64_t half128_slot() const { return half128_connected_ && !released_ ? half128_slot_ : 0; }

  py::bytes half128_call() const {
    TORCH_CHECK(half128_connected_ && !released_, "the half's 128-byte-line mailbox is not connected");
    Half128Params p{};
    p.members = world_ / 2;
    p.member = rank_ % p.members;
    p.rank = rank_;
    for (int j = 0; j < p.members; ++j) p.box[j] = half128_box_[rank_ - p.member + j];
    p.state = half128_state_;
    p.abort = abort_device_;
    p.slot = half128_slot_;
    return py::bytes(reinterpret_cast<const char*>(&p), sizeof(p));
  }

  // Mailbox of 128-byte lines (hier128_kernel) for FP32 partials [rows, dims], after connect_hier: hier128_lines, a line a
  // row of each half-member (small_gather_launch.h), then the 64-bit generation, the ticket and the row lines' generation.
  // half_rows > 0: as large as hier16_kernel needs it for so many FP16 rows of this width (hier16_units).
  // Returns this rank's IPC handle; connect_hier128 maps the half-members' and the partner's.
  py::bytes open_hier128(int64_t rows, int64_t dims, int64_t half_rows) {
    const int half = world_ / 2;
    TORCH_CHECK(hier_connected_ && h128_own_ == nullptr && rows > 0 && dims > 0 && dims % (4 * half) == 0
                    && rows <= kMaxBulkBytes / 4 / dims && half_rows >= 0 && half_rows <= kMaxBulkBytes / 2 / dims,
                "hierarchical 128-byte-line all-reduce opens once after connect_hier with positive rows and columns up "
                "to ", kMaxBulkBytes, " bytes");
    h128_lines_ = 8 * h128_units(rows, dims);
    h16_units_ = h128_units(half_rows, dims);
    h16_dims_ = dims;
    h128_slot_ = std::max(h128_lines_, 4 * (h16_units_ + h16_units_ % 2));  // even: a stage-3 slot is half of one
    const int row_pairs = int((dims / half + kPairColumns - 1) / kPairColumns);
    const size_t lines = hier128_lines(half, h128_slot_) + kRowSlots * half * hier128_row_lines(h128_slot_, row_pairs);
    const size_t total = lines * kLineBytes + 3 * sizeof(uint64_t);
    check(cudaMalloc(&h128_own_, total), "128-byte-line mailbox allocation");
    check(cudaMemset(h128_own_, 0, total), "128-byte-line mailbox clear");
    check(cudaDeviceSynchronize(), "128-byte-line mailbox clear");  // Zeroed before the handle is published.
    h128_box_[rank_] = reinterpret_cast<unsigned char*>(h128_own_);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(h128_own_) % kLineBytes == 0, "128-byte-line mailbox alignment");
    h128_state_ = reinterpret_cast<uint64_t*>(h128_box_[rank_] + lines * kLineBytes);
    cudaIpcMemHandle_t value;
    check(cudaIpcGetMemHandle(&value, h128_own_), "128-byte-line IPC export");
    return py::bytes(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  void connect_hier128(const std::vector<py::bytes>& handles) {
    TORCH_CHECK(h128_own_ != nullptr && !h128_connected_ && int(handles.size()) == world_,
                "hierarchical 128-byte-line all-reduce connects once after open_hier128 with one handle per rank");
    map_peers(handles, h128_box_, [&](int peer) { return hier_peer(peer); });
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_), "SM count");
    constexpr Kernel kernels[] = {Kernel::kHier128, Kernel::kHier128F32, Kernel::kHier128Terms, Kernel::kHier16,
                                  Kernel::kHier16Pair};
    for (int k = 0; k < 5; ++k) {
      int per_sm = 0;
      check(occupancy(kernels[k], &per_sm), "occupancy");
      h128_blocks_[k] = std::max(1, per_sm * sms / 2);  // half the resident blocks (header: two communicators)
    }
    h128_connected_ = true;
  }

  // A mailbox of `lines` zeroed 16-byte lines for a kernel of another module (sm70/ds41_draft_tokens.cu), mapped like
  // the hierarchical ones after connect_hier. lines_boxes() are then the device addresses of this rank's, its
  // half-members' and its partner's (0: unmapped). Such a kernel's launch goes between begin(stream) and
  // finish(stream, begin's result), which order it with this communicator's other launches.
  py::bytes open_lines(int64_t lines) {
    TORCH_CHECK(hier_connected_ && lines_own_ == nullptr && lines > 0 && lines <= kMaxBulkBytes / 16,
                "a line mailbox opens once after connect_hier");
    check(cudaMalloc(&lines_own_, size_t(lines) * sizeof(uint4)), "line mailbox allocation");
    check(cudaMemset(lines_own_, 0, size_t(lines) * sizeof(uint4)), "line mailbox clear");
    check(cudaDeviceSynchronize(), "line mailbox clear");  // Zeroed before the handle is published.
    lines_box_[rank_] = reinterpret_cast<unsigned char*>(lines_own_);
    cudaIpcMemHandle_t value;
    check(cudaIpcGetMemHandle(&value, lines_own_), "line mailbox IPC export");
    return py::bytes(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  void connect_lines(const std::vector<py::bytes>& handles) {
    TORCH_CHECK(lines_own_ != nullptr && !lines_connected_ && int(handles.size()) == world_,
                "a line mailbox connects once after open_lines with one handle per rank");
    map_peers(handles, lines_box_, [&](int peer) { return hier_peer(peer); });
    lines_connected_ = true;
  }

  std::vector<int64_t> lines_boxes() const {
    std::vector<int64_t> out;
    if (lines_connected_ && !released_)
      for (int r = 0; r < world_; ++r) out.push_back(reinterpret_cast<int64_t>(lines_box_[r]));
    return out;
  }

  int64_t abort_flag() const { return reinterpret_cast<int64_t>(abort_device_); }

  unsigned long long begin(int64_t stream) {
    TORCH_CHECK((lines_connected_ || h128_connected_ || g128_connected_ || half128_connected_) && !released_,
                "no mailbox of another module's kernels is connected");
    return join_stream(reinterpret_cast<cudaStream_t>(stream));
  }

  void finish(int64_t stream, unsigned long long capture) {
    record_launch_tail(cudaSuccess, reinterpret_cast<cudaStream_t>(stream), capture);
  }

  // Units (warps' 4 line pairs) of a [rows, dims] all-reduce over 128-byte lines, 0 when the shape is outside it.
  int64_t hier128_units(int64_t rows, int64_t dims, bool f32) const {
    if (!h128_connected_ || rows <= 0 || dims <= 0 || dims % (4 * (world_ / 2)) != 0 || rows > kMaxBulkBytes / 4 / dims)
      return 0;
    const long long units = h128_units(rows, dims);
    return units * (f32 ? 16 : 8) <= h128_lines_ ? units : 0;
  }

  // One call of the hierarchical all-reduce over 128-byte lines: allreduce_hier's sums; send 16-byte aligned (FP16 rows
  // with an addend: 8), recv FP16 8-byte or, with f32, FP32 16-byte aligned. weights: 0, or FP32 [rows, kTerms] for a
  // send of kTerms FP16 rows per row (Hier128Params; FP16 recv and an addend). Caller checked hier128_units.
  Hier128Params hier128_params(int64_t send, int64_t recv, int64_t rows, int64_t dims, bool f32, int64_t addend,
                               int64_t weights) const {
    const long long units = hier128_units(rows, dims, f32);
    TORCH_CHECK(connected_ && !released_ && units > 0 && send % (addend ? 8 : 16) == 0 && addend % 8 == 0
                    && recv % (f32 ? 16 : 8) == 0 && (weights == 0 || (weights % 4 == 0 && addend != 0 && !f32)),
                "hierarchical 128-byte-line all-reduce shape or alignment is not admitted");
    return h128_call(send, recv, rows, dims, addend, weights);
  }

  // Units of a [rows, dims] all-reduce with FP16 on every hop (hier16_kernel) in the same mailbox, 0 when it was not opened for
  // the shape.
  int64_t hier16_units(int64_t rows, int64_t dims) const {
    if (!h128_connected_ || rows <= 0 || dims != h16_dims_ || rows > kMaxBulkBytes / 2 / dims) return 0;
    const long long units = h128_units(rows, dims);
    return units <= h16_units_ ? units : 0;
  }

  // One such call: send, addend (0: none) and recv are FP16 [rows, dims], 8-byte aligned; recv may be send. This rank's part is
  // send / scale or, with an addend, send + addend; recv is the parts' sum. Caller checked hier16_units.
  void allreduce_hier16(int64_t send, int64_t recv, int64_t rows, int64_t dims, int64_t stream_value, double scale,
                        int64_t addend) {
    int exponent = 0;
    TORCH_CHECK(connected_ && !released_ && hier16_units(rows, dims) > 0 && send % 8 == 0 && recv % 8 == 0 && addend % 8 == 0
                    && std::frexp(scale, &exponent) == 0.5 && std::abs(exponent) < 15,
                "hierarchical FP16-line all-reduce shape, alignment or scale is not admitted");
    const Hier128Params q = h128_call(send, recv, rows, dims, addend, 0);
    auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    const auto capture = join_stream(stream);
    const long long blocks = std::min<long long>((q.units + 7) / 8, h128_blocks_[addend ? 4 : 3]);
    record_launch_tail(launch_hier16(q, float(scale), unsigned(blocks), stream), stream, capture);
  }

  void allreduce_hier128(int64_t send, int64_t recv, int64_t rows, int64_t dims, int64_t stream_value, bool f32,
                         int64_t addend, int64_t weights) {
    const Hier128Params q = hier128_params(send, recv, rows, dims, f32, addend, weights);
    auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    const auto capture = join_stream(stream);
    const long long blocks = std::min<long long>((q.units + 7) / 8, h128_blocks_[weights ? 2 : f32]);
    record_launch_tail(launch_hier128(q, f32, unsigned(blocks), stream), stream, capture);
  }

  // The parameters of such a call, for a kernel of another module that makes it (sm70/ds41_hc.cu): its launch goes
  // between begin(stream) and finish(stream, begin's result), in place of one allreduce_hier128. It takes the sums from the
  // mailbox (sum_unit's kLand false): there is no recv.
  py::bytes hier128_call(int64_t send, int64_t rows, int64_t dims, int64_t addend, int64_t weights) const {
    const Hier128Params q = hier128_params(send, 0, rows, dims, false, addend, weights);
    return py::bytes(reinterpret_cast<const char*>(&q), sizeof(q));
  }

  // The mailbox and routes of these calls without a sum, for a kernel of another module that makes one of their sequence with lines
  // of its own (sm70/ds41_hc_quarter.cu's taps).
  py::bytes hier128_box() const {
    TORCH_CHECK(h128_connected_ && !released_, "the 128-byte-line mailbox is not connected");
    Hier128Params q{};
    for (int r = 0; r < kMaxWorld; ++r) q.box[r] = h128_box_[r];
    q.state = h128_state_;
    q.abort = abort_device_;
    q.slot = h128_slot_;
    q.rank = rank_;
    q.world = world_;
    return py::bytes(reinterpret_cast<const char*>(&q), sizeof(q));
  }

  // Lines one slot needs for a [rows, dims] all-reduce with FP16 (or, f32, FP32) sums (0 when the shape is
  // outside this communicator).
  long long reduce_lines(int64_t rows, int64_t dims, bool f32) const {
    if (!reduce_connected_ || rows <= 0 || dims <= 0 || dims % (4 * world_) != 0) return 0;
    const long long lines = rows * (dims / world_) / 2;
    const long long need = (1 + regions_) * lines + (f32 ? lines : lines / 2);
    return need <= capacity_lines_ ? need : 0;
  }

  // send: FP32 [rows, dims] partials; recv: FP16 (f32: FP32) [rows, dims] rank-ordered sums. Caller checked
  // reduce_lines.
  void allreduce(int64_t send, int64_t recv, int64_t rows, int64_t dims, int64_t stream_value, bool f32) {
    TORCH_CHECK(connected_ && !released_ && reduce_lines(rows, dims, f32) > 0,
                "small all-reduce shape is not admitted");
    auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    const auto capture = join_stream(stream);
    ReduceParams q{};
    fill_base_params(q.base);
    q.send = reinterpret_cast<const float*>(send);
    q.recv = reinterpret_cast<void*>(recv);
    q.f32 = f32;
    q.rows = int(rows);
    q.dims = int(dims);
    q.slice = int(dims / world_);
    q.lines = rows * (dims / world_) / 2;
    q.neighbours_max = regions_;
    for (int k = 0; k < kSplit; ++k)
      for (int j = 0; j < kMaxWorld; ++j) q.via[k][j] = j < world_ ? via_[k][j] : -1;
    for (int a = 0; a < kMaxWorld; ++a)
      for (int b = 0; b < kMaxWorld; ++b) {
        q.ordinal[a][b] = a < world_ && b < world_ ? ordinal_[a][b] : -1;
        q.far[a][b] = -1;
      }
    for (int a = 0; a < world_; ++a)
      for (int b = 0; b < world_; ++b)
        if (ordinal_[a][b] >= 0) q.far[a][ordinal_[a][b]] = b;
    // The widest role: the transit relay scans world x regions x lines items (about a third its own).
    const long long work = std::max<long long>(q.lines, (long long)world_ * regions_ * q.lines / 4);
    const long long blocks = std::min<long long>((work + kThreads - 1) / kThreads, reduce_row_blocks_);
    record_launch_tail(launch_allreduce(q, unsigned(blocks), unsigned(world_ + 2), stream), stream, capture);
  }

  // Bulk all-reduce mailbox for FP32 partials of up to `bytes` per rank (after connect_reduce). `wide`: phase-2
  // slots hold FP32 sums (allreduce_bulk_f32) instead of FP16 (slot bytes s1 instead of s1 / 2). Returns
  // this rank's IPC handle; connect_bulk maps every NVLink neighbour's (the only ranks this rank writes).
  py::bytes open_bulk(int64_t bytes, bool wide) {
    TORCH_CHECK(reduce_connected_ && bulk_own_ == nullptr && bytes > 0 && bytes % (16 * world_) == 0
                    && bytes <= kMaxBulkBytes,
                "bulk all-reduce opens once after connect_reduce with a positive capacity up to ", kMaxBulkBytes,
                " bytes, a multiple of 16 x world");
    bulk_s1_ = bytes / world_;
    bulk_s2_ = wide ? bulk_s1_ : bulk_s1_ / 2;
    bulk_wide_ = wide;
    bulk_parity_bytes_ = (long long)world_ * (1 + regions_) * bulk_s1_ + (long long)world_ * bulk_s2_;
    bulk_flags_ = 2 * bulk_parity_bytes_;
    const size_t total = size_t(bulk_flags_) + size_t(2) * world_ * (2 + regions_) * kMaxBulkChunks * sizeof(uint32_t);
    check(cudaMalloc(&bulk_own_, total), "bulk mailbox allocation");
    check(cudaMemset(bulk_own_, 0, total), "bulk mailbox clear");
    check(cudaDeviceSynchronize(), "bulk mailbox clear");  // Zeroed before the handle is published.
    bulk_box_[rank_] = reinterpret_cast<unsigned char*>(bulk_own_);
    cudaIpcMemHandle_t value;
    check(cudaIpcGetMemHandle(&value, bulk_own_), "bulk IPC export");
    return py::bytes(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  void connect_bulk(const std::vector<py::bytes>& handles) {
    TORCH_CHECK(bulk_own_ != nullptr && !bulk_connected_ && int(handles.size()) == world_,
                "bulk all-reduce connects once after open_bulk with one handle per rank");
    map_peers(handles, bulk_box_, [&](int peer) { return mailbox_[peer] != nullptr; });
    int per_sm = 0, sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_), "SM count");
    check(occupancy(Kernel::kBulk, &per_sm), "occupancy");
    bulk_row_blocks_[0] = std::max(1, per_sm * sms / (2 * (world_ + 2)));
    check(occupancy(Kernel::kBulkF32, &per_sm), "occupancy");
    bulk_row_blocks_[1] = std::max(1, per_sm * sms / (2 * (world_ + 2)));
    bulk_connected_ = true;
  }

  // Rows per chunk for a [rows, dims] bulk all-reduce (FP32 output: `f32`), or 0 when the shape is outside its
  // mailbox (FP32 output needs a wide one).
  int64_t bulk_chunk_rows(int64_t rows, int64_t dims, bool f32) const {
    if (!bulk_connected_ || (f32 && !bulk_wide_) || rows <= 0 || dims <= 0 || dims % (8 * world_) != 0) return 0;
    const long long slice_bytes = dims / world_ * 4;
    if (rows * slice_bytes > bulk_s1_) return 0;
    return (rows + kMaxBulkChunks - 1) / kMaxBulkChunks;
  }

  // send: FP32 [rows, dims] partials (16-byte aligned); recv: FP16 [rows, dims] rank-ordered sums (8-byte aligned).
  void allreduce_bulk(int64_t send, int64_t recv, int64_t rows, int64_t dims, int64_t stream_value) {
    launch_bulk<__half>(send, recv, rows, dims, stream_value);
  }

  // send: FP32 [rows, dims] partials; recv: FP32 [rows, dims] rank-ordered sums (both 16-byte aligned; wide mailbox).
  void allreduce_bulk_f32(int64_t send, int64_t recv, int64_t rows, int64_t dims, int64_t stream_value) {
    launch_bulk<float>(send, recv, rows, dims, stream_value);
  }

  template <typename Out>
  void launch_bulk(int64_t send, int64_t recv, int64_t rows, int64_t dims, int64_t stream_value) {
    constexpr bool f32 = std::is_same<Out, float>::value;
    const int64_t chunk_rows = bulk_chunk_rows(rows, dims, f32);
    TORCH_CHECK(connected_ && !released_ && chunk_rows > 0 && send % 16 == 0 && recv % int64_t(sizeof(Out) * 4) == 0,
                "bulk all-reduce shape or alignment is not admitted");
    auto stream = reinterpret_cast<cudaStream_t>(stream_value);
    const auto capture = join_stream(stream);
    BulkParams q{};
    q.send = reinterpret_cast<const float*>(send);
    q.recv = reinterpret_cast<__half*>(recv);
    for (int r = 0; r < kMaxWorld; ++r) q.box[r] = bulk_box_[r];
    q.state = state_;
    q.abort = abort_device_;
    q.s1 = bulk_s1_;
    q.s2 = bulk_s2_;
    q.parity_bytes = bulk_parity_bytes_;
    q.flags = bulk_flags_;
    q.rows = int(rows);
    q.dims = int(dims);
    q.slice = int(dims / world_);
    q.chunk_rows = int(chunk_rows);
    q.chunks = int((rows + chunk_rows - 1) / chunk_rows);
    q.regions = regions_;
    q.rank = rank_;
    q.world = world_;
    q.direct = direct_;
    for (int k = 0; k < kSplit; ++k)
      for (int j = 0; j < kMaxWorld; ++j) {
        q.forward[k][j] = forward_[k][j];
        q.via[k][j] = j < world_ ? via_[k][j] : -1;
      }
    for (int a = 0; a < kMaxWorld; ++a)
      for (int b = 0; b < kMaxWorld; ++b) {
        q.ordinal[a][b] = a < world_ && b < world_ ? ordinal_[a][b] : -1;
        q.far[a][b] = -1;
      }
    for (int a = 0; a < world_; ++a)
      for (int b = 0; b < world_; ++b)
        if (ordinal_[a][b] >= 0) q.far[a][ordinal_[a][b]] = b;
    for (int r = 0; r < kMaxWorld; ++r) q.order[r] = order_[r];
    const long long units = (long long)(world_ - 1) * q.chunks;
    const long long blocks = std::min<long long>(units, bulk_row_blocks_[f32]);
    const cudaError_t launched =
        providerone::small_gather::launch_bulk(q, f32, unsigned(blocks), unsigned(world_ + 2), stream);
    record_launch_tail(launched, stream, capture);
  }

  // Test-only: start the generation sequence after `last` (every rank seeds the
  // same value) so wrap handling is exercised. Only before the first gather.
  void seed_generation(int64_t last) {
    TORCH_CHECK(!has_tail_ && !released_ && last >= 0 && last <= 0xFFFFFFFFll,
                "small all-gather generation is seeded once before any gather");
    const uint32_t value = uint32_t(last);
    check(cudaMemcpy(state_, &value, sizeof(value), cudaMemcpyHostToDevice), "generation seed");
  }

  // Ends spinning kernels; their outputs are undefined. Teardown only.
  void abort() {
    if (abort_host_ != nullptr) *reinterpret_cast<volatile int*>(abort_host_) = 1;
    aborted_ = true;
  }

  // Callers fence the device first, so no local kernel uses any mapping. In an
  // ordinary close every rank issued the same calls, so every write into this
  // mailbox was consumed by a completed local call and no peer still writes it.
  // After abort() peers may still be inside (or not yet past) a gather that
  // writes this mailbox through their IPC mapping. The CUDA documentation does
  // not define freeing an allocation that another process still has mapped, so
  // an aborted communicator deliberately retains its own mailboxes (bounded: the
  // LL mailbox's 4 * world * capacity bytes plus the bulk and hierarchical
  // mailboxes when opened, per aborted communicator) until process exit.
  void release() {
    if (released_) return;
    released_ = true;
    cudaError_t first = cudaSuccess;
    auto keep = [&](cudaError_t status) { if (first == cudaSuccess && status != cudaSuccess) first = status; };
    for (void* mapped : opened_) keep(cudaIpcCloseMemHandle(mapped));
    opened_.clear();
    if (tail_ != nullptr) keep(cudaEventDestroy(tail_));
    if (own_ != nullptr && !aborted_) keep(cudaFree(own_));  // Retained after abort (above).
    if (bulk_own_ != nullptr && !aborted_) keep(cudaFree(bulk_own_));
    if (h128_own_ != nullptr && !aborted_) keep(cudaFree(h128_own_));
    if (lines_own_ != nullptr && !aborted_) keep(cudaFree(lines_own_));
    if (g128_own_ != nullptr && !aborted_) keep(cudaFree(g128_own_));
    if (half128_own_ != nullptr && !aborted_) keep(cudaFree(half128_own_));
    if (state_ != nullptr) keep(cudaFree(state_));
    if (abort_host_ != nullptr) keep(cudaFreeHost(abort_host_));
    tail_ = nullptr;
    own_ = nullptr;
    bulk_own_ = nullptr;
    h128_own_ = nullptr;
    lines_own_ = nullptr;
    g128_own_ = nullptr;
    half128_own_ = nullptr;
    state_ = nullptr;
    abort_host_ = nullptr;
    check(first, "release");
  }

 private:
  long long h128_units(int64_t rows, int64_t dims) const {
    const long long part = dims / (world_ / 2), pairs = rows * ((part + kPairColumns - 1) / kPairColumns);
    return (pairs + kUnitPairs - 1) / kUnitPairs;
  }

  // A call in the mailbox of 128-byte lines.
  Hier128Params h128_call(int64_t send, int64_t recv, int64_t rows, int64_t dims, int64_t addend, int64_t weights) const {
    Hier128Params q{};
    q.send = reinterpret_cast<const void*>(send);
    q.weights = reinterpret_cast<const float*>(weights);
    q.addend = reinterpret_cast<const __half*>(addend);
    q.recv = reinterpret_cast<void*>(recv);
    for (int r = 0; r < kMaxWorld; ++r) q.box[r] = h128_box_[r];
    q.state = h128_state_;
    q.abort = abort_device_;
    q.slot = h128_slot_;
    q.units = h128_units(rows, dims);
    q.dims = int(dims);
    q.part = int(dims / (world_ / 2));
    q.row_pairs = (q.part + kPairColumns - 1) / kPairColumns;
    q.pairs = rows * q.row_pairs;
    q.rank = rank_;
    q.world = world_;
    return q;
  }

  // The half-members and the partner of a hierarchical path.
  bool hier_peer(int peer) const {
    const int half = world_ / 2, first = rank_ - rank_ % half;
    return (peer >= first && peer < first + half) || peer == (rank_ + half) % world_;
  }

  // Maps the mailboxes of the other ranks this one writes into box.
  template <class Writes>
  void map_peers(const std::vector<py::bytes>& handles, unsigned char* (&box)[kMaxWorld], Writes writes) {
    for (int peer = 0; peer < world_; ++peer) {
      if (peer == rank_ || !writes(peer)) continue;
      const std::string raw = handles[peer];
      TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "IPC handle size mismatch");
      cudaIpcMemHandle_t value;
      std::memcpy(&value, raw.data(), sizeof(value));
      void* mapped = nullptr;
      check(cudaIpcOpenMemHandle(&mapped, value, cudaIpcMemLazyEnablePeerAccess), "peer mailbox IPC open");
      box[peer] = reinterpret_cast<unsigned char*>(mapped);
      opened_.push_back(mapped);
    }
  }

  unsigned long long join_stream(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    unsigned long long capture = 0;
    check(cudaStreamGetCaptureInfo(stream, &status, &capture), "capture query");
    if (status != cudaStreamCaptureStatusActive) capture = 0;
    // Join only within the same capture or between uncaptured streams.
    if (has_tail_ && tail_stream_ != stream && tail_capture_ == capture)
      check(cudaStreamWaitEvent(stream, tail_, 0), "stream join");
    return capture;
  }

  // launched: the launcher's cudaGetLastError() right after its launch.
  void record_launch_tail(cudaError_t launched, cudaStream_t stream, unsigned long long capture) {
    check(launched, "launch");
    check(cudaEventRecord(tail_, stream), "stream tail");
    has_tail_ = true;
    tail_stream_ = stream;
    tail_capture_ = capture;
  }

  Gather128Params gather128_routes() const {
    Gather128Params p{};
    p.state = g128_state_;
    p.abort = abort_device_;
    p.slot = g128_slot_;
    p.rank = rank_;
    p.world = world_;
    p.direct = direct_;
    for (int r = 0; r < kMaxWorld; ++r) {
      p.box[r] = g128_box_[r];
      p.order[r] = order_[r];
      for (int k = 0; k < kSplit; ++k) p.forward[k][r] = forward_[k][r];
    }
    return p;
  }

  void fill_base_params(Params& p) const {
    p.capacity = capacity_lines_;
    for (int r = 0; r < kMaxWorld; ++r) p.mailbox[r] = mailbox_[r];
    p.state = state_;
    p.abort = abort_device_;
    for (int k = 0; k < kSplit; ++k)
      for (int r = 0; r < kMaxWorld; ++r) p.forward[k][r] = forward_[k][r];
    p.direct = direct_;
    p.rank = rank_;
    p.world = world_;
    for (int r = 0; r < kMaxWorld; ++r) p.order[r] = order_[r];
  }

  int rank_ = 0, world_ = 0, device_ = 0;
  long long capacity_lines_ = 0;
  size_t mailbox_bytes_ = 0;
  void* own_ = nullptr;
  uint32_t* state_ = nullptr;
  int* abort_host_ = nullptr;
  int* abort_device_ = nullptr;
  uint4* mailbox_[kMaxWorld];
  uint32_t forward_[kSplit][kMaxWorld] = {};
  uint32_t direct_ = 0;
  int order_[kMaxWorld] = {};
  long long row_blocks_ = 1, reduce_row_blocks_ = 1;
  int via_[kSplit][kMaxWorld] = {};
  int ordinal_[kMaxWorld][kMaxWorld] = {};
  int regions_ = 0;
  bool reduce_connected_ = false;
  void* bulk_own_ = nullptr;
  unsigned char* bulk_box_[kMaxWorld] = {};
  long long bulk_s1_ = 0, bulk_s2_ = 0, bulk_parity_bytes_ = 0, bulk_flags_ = 0;
  long long bulk_row_blocks_[2] = {1, 1};  // per output type: FP16, FP32
  bool bulk_connected_ = false, bulk_wide_ = false;
  std::vector<void*> opened_;
  cudaEvent_t tail_ = nullptr;
  cudaStream_t tail_stream_ = nullptr;
  unsigned long long tail_capture_ = 0;
  bool has_tail_ = false, connected_ = false, released_ = false, aborted_ = false;
  bool hier_connected_ = false;
  int hier_blocks_ = 1;
  void* h128_own_ = nullptr;
  unsigned char* h128_box_[kMaxWorld] = {};
  uint64_t* h128_state_ = nullptr;
  long long h128_slot_ = 0;   // lines of a stage-1 slot
  long long h128_lines_ = 0;  // of them for hier128_kernel's FP32 partials
  long long h16_units_ = 0, h16_dims_ = 0;  // what hier16_kernel's rows may have
  int h128_blocks_[5] = {1, 1, 1, 1, 1};  // FP16 sums, FP32 sums, FP16 sums of weighted terms; hier16's, of pairs
  bool h128_connected_ = false;
  void* lines_own_ = nullptr;
  unsigned char* lines_box_[kMaxWorld] = {};
  bool lines_connected_ = false;
  void* g128_own_ = nullptr;
  unsigned char* g128_box_[kMaxWorld] = {};
  uint64_t* g128_state_ = nullptr;
  long long g128_slot_ = 0, g128_row_blocks_ = 1;
  bool g128_connected_ = false;
  void* half128_own_ = nullptr;
  unsigned char* half128_box_[kMaxWorld] = {};
  uint64_t* half128_state_ = nullptr;
  long long half128_slot_ = 0;  // lines of a parity
  bool half128_connected_ = false;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<SmallGather>(m, "SmallGather")
      .def(py::init<int64_t, int64_t, int64_t>())
      .def("handle", &SmallGather::handle)
      .def("pci_bus_id", &SmallGather::pci_bus_id)
      .def_property_readonly_static("split", [](py::object) { return kSplit; })
      .def("connect", &SmallGather::connect)
      .def("gather", &SmallGather::gather)
      .def("connect_reduce", &SmallGather::connect_reduce)
      .def("reduce_lines", &SmallGather::reduce_lines, py::arg("rows"), py::arg("dims"), py::arg("f32") = false)
      .def("allreduce", &SmallGather::allreduce, py::arg("send"), py::arg("recv"), py::arg("rows"), py::arg("dims"),
           py::arg("stream"), py::arg("f32") = false)
      .def("connect_hier", &SmallGather::connect_hier)
      .def("hier_lines", &SmallGather::hier_lines, py::arg("rows"), py::arg("dims"), py::arg("f32") = false)
      .def("allreduce_hier", &SmallGather::allreduce_hier, py::arg("send"), py::arg("recv"), py::arg("rows"),
           py::arg("dims"), py::arg("stream"), py::arg("f32") = false, py::arg("addend") = 0)
      .def("open_hier128", &SmallGather::open_hier128, py::arg("rows"), py::arg("dims"), py::arg("half_rows") = 0)
      .def("connect_hier128", &SmallGather::connect_hier128)
      .def("hier128_units", &SmallGather::hier128_units, py::arg("rows"), py::arg("dims"), py::arg("f32") = false)
      .def("hier128_call", &SmallGather::hier128_call)
      .def("hier128_box", &SmallGather::hier128_box)
      .def("allreduce_hier128", &SmallGather::allreduce_hier128, py::arg("send"), py::arg("recv"), py::arg("rows"),
           py::arg("dims"), py::arg("stream"), py::arg("f32") = false, py::arg("addend") = 0, py::arg("weights") = 0)
      .def("hier16_units", &SmallGather::hier16_units)
      .def("allreduce_hier16", &SmallGather::allreduce_hier16, py::arg("send"), py::arg("recv"), py::arg("rows"),
           py::arg("dims"), py::arg("stream"), py::arg("scale") = 1.0, py::arg("addend") = 0)
      .def("open_gather128", &SmallGather::open_gather128)
      .def("connect_gather128", &SmallGather::connect_gather128)
      .def("gather128_lines", &SmallGather::gather128_lines)
      .def("gather128", &SmallGather::gather128)
      .def("gather128_call", &SmallGather::gather128_call)
      .def("gather128_slot", &SmallGather::gather128_slot)
      .def("open_half128", &SmallGather::open_half128)
      .def("connect_half128", &SmallGather::connect_half128)
      .def("half128_call", &SmallGather::half128_call)
      .def("half128_slot", &SmallGather::half128_slot)
      .def("open_lines", &SmallGather::open_lines)
      .def("connect_lines", &SmallGather::connect_lines)
      .def("lines_boxes", &SmallGather::lines_boxes)
      .def("abort_flag", &SmallGather::abort_flag)
      .def("begin", &SmallGather::begin)
      .def("finish", &SmallGather::finish)
      .def("open_bulk", &SmallGather::open_bulk, py::arg("bytes"), py::arg("wide") = false)
      .def("connect_bulk", &SmallGather::connect_bulk)
      .def("bulk_chunk_rows", &SmallGather::bulk_chunk_rows, py::arg("rows"), py::arg("dims"), py::arg("f32") = false)
      .def("allreduce_bulk", &SmallGather::allreduce_bulk)
      .def("allreduce_bulk_f32", &SmallGather::allreduce_bulk_f32)
      .def_property_readonly_static("max_bulk", [](py::object) { return kMaxBulkBytes; })
      .def("seed_generation", &SmallGather::seed_generation)
      .def_property_readonly_static("max_capacity", [](py::object) { return kMaxCapacityBytes; })
      .def("abort", &SmallGather::abort)
      .def("release", &SmallGather::release);
}
