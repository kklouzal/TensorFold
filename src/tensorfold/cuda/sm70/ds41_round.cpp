// SPDX-License-Identifier: Apache-2.0
// Tensor checks and stream for ds41_round.cu.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <limits>

#include "ds41_round_launch.h"

namespace {
using namespace ds41_round;
using at::Tensor;

template <typename T>
T* data(const Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
              "DSpark round: ", name, " must be contiguous ", type, " ", shape, " on one CUDA device");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % sizeof(T) == 0, "DSpark round: alignment of ", name);
  return static_cast<T*>(t.data_ptr());
}
template <typename T>
T* quads(const Tensor& t, const torch::Device& device, at::ScalarType type, at::IntArrayRef shape, const char* name) {
  T* const p = data<T>(t, device, type, shape, name);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(p) % sizeof(uint4) == 0, "DSpark round: ", name, " must be 16-byte aligned");
  return p;
}
cudaStream_t stream_of(const torch::Device& device) { return c10::cuda::getCurrentCUDAStream(device.index()).stream(); }

void run_finish(const Tensor& logits, const Tensor& token_req, const Tensor& first, const Tensor& positions, const Tensor& noise,
                const std::vector<Tensor>& status, Tensor found, Tensor arrived, Tensor out, int64_t block, int64_t first_id,
                const std::optional<Tensor>& masks) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && first.dim() == 1, "DSpark round: CUDA logits [rows, width]");
  const auto device = logits.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t rows = logits.size(0), width = logits.size(1), lanes = first.size(0) - 1;
  TORCH_CHECK(lanes >= 1 && lanes <= kMaxLanes && block >= 1 && block <= kMaxBlock && rows >= lanes && rows <= lanes * block,
              "DSpark round: ", rows, " verify rows of ", lanes, " lanes with blocks of ", block);
  TORCH_CHECK(width >= 1 && first_id >= 0 && first_id + width <= 1 << 24, "DSpark round: vocabulary ids are exact in FP32");
  TORCH_CHECK(!status.empty() && status.size() <= 1 + kMaxStates, "DSpark round: one Engram and up to ", kMaxStates, " C2 words");
  Finish a{};
  a.logits = data<float>(logits, device, at::kFloat, {rows, width}, "logits");
  a.token_req = data<const int>(token_req, device, at::kInt, {rows}, "the rows' lanes");
  a.first = data<const int>(first, device, at::kInt, {lanes + 1}, "the lanes' first rows");
  a.positions = data<const int64_t>(positions, device, at::kLong, {rows}, "positions");
  a.noise = data<const int64_t>(noise, device, at::kLong, {2, lanes}, "the lanes' seeds and inverse temperatures");
  for (const Tensor& word : status) a.status[a.words++] = data<const int>(word, device, at::kInt, {1}, "a status word");
  if (masks) {
    TORCH_CHECK(masks->dim() == 1 && width % 32 == 0 && masks->size(0) >= lanes * block &&
                    (masks->size(0) - lanes * block) % (width / 32) == 0, "DSpark round: the rows' masks, and whole masks");
    a.masks = data<const int>(*masks, device, at::kInt, {masks->size(0)}, "the rows' masks");
  }
  TORCH_CHECK(arrived.dim() == 1 && arrived.size(0) >= rows, "DSpark round: a counter a row");
  a.arrived = data<int>(arrived, device, at::kInt, {arrived.size(0)}, "the rows' counters");
  a.found = reinterpret_cast<Found*>(quads<uint8_t>(
      found, device, at::kByte, {arrived.size(0) * kParts * static_cast<int64_t>(sizeof(Found))}, "the parts' results"));
  a.out = data<float>(out, device, at::kFloat, {(2 * lanes * block + 1) * kPacketWords}, "the packet");
  a.rows = static_cast<int>(rows);
  a.lanes = static_cast<int>(lanes);
  a.block = static_cast<int>(block);
  a.width = static_cast<int>(width);
  a.first_id = static_cast<int>(first_id);
  C10_CUDA_CHECK(finish(a, stream_of(device)));
}

using Copies = std::tuple<Tensor, Tensor, double, double>;         // the slots' staged continuations, since where, copy_break, copy_price
using Rows = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>;   // ids, positions, valid, lanes, slots
using Post = std::tuple<Tensor, Tensor>;                           // pinned host words, the device's count of frames

// drafts and confidence: [lanes, the head's depth], row major with any lane stride; kept: [lanes, the frame's depth].
void run_layout(const Tensor& drafts, const Tensor& confidence, const std::optional<Copies>& copies, const Tensor& staged,
                int64_t scratch, const std::vector<int64_t>& sizes, double price, int64_t forced, const Rows& frame, Tensor qsl,
                Tensor row_of, Tensor kept, Tensor flags, const std::optional<Post>& post, const std::optional<Tensor>& steady) {
  TORCH_CHECK(drafts.is_cuda() && drafts.dim() == 2 && confidence.dim() == 2 && staged.dim() == 2 && kept.dim() == 2,
              "DSpark layout: CUDA operands");
  const auto device = drafts.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t lanes = drafts.size(0), own = drafts.size(1), depth = kept.size(1), count = static_cast<int64_t>(sizes.size());
  TORCH_CHECK(lanes >= 1 && lanes <= kMaxLanes && own >= 1 && own <= depth && depth < kMaxBlock &&
                  lanes * (depth + 1) <= kThreads && (own == depth || copies),
              "DSpark layout: ", lanes, " lanes of ", own, " and ", depth, " drafts");
  TORCH_CHECK(count >= 1 && count <= kMaxSizes && forced < count, "DSpark layout: row counts");
  Layout a{};
  for (int64_t s = 0; s < count; ++s) {
    TORCH_CHECK(sizes[s] > (s ? sizes[s - 1] : lanes) && sizes[s] <= lanes * (depth + 1), "DSpark layout: ascending row counts");
    a.size[s] = static_cast<int>(sizes[s]);
  }
  const auto lane_rows = [&](const Tensor& t, at::ScalarType type, const char* name) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == type && t.size(0) == lanes && t.size(1) == own &&
                    (t.stride(1) == 1 || own == 1) && t.stride(0) >= own, "DSpark layout: ", name);
    return t.data_ptr();
  };
  a.drafts = static_cast<const int64_t*>(lane_rows(drafts, at::kLong, "drafts"));
  a.confidence = static_cast<const float*>(lane_rows(confidence, at::kFloat, "confidences"));
  a.draft_stride = drafts.stride(0);
  a.confidence_stride = confidence.stride(0);
  if (copies) {
    const auto& [rows, since, breaks, price_of_copies] = *copies;
    TORCH_CHECK(rows.dim() == 2 && rows.size(0) > scratch && rows.size(1) >= 2, "DSpark layout: a continuation a slot");
    a.copies = data<const int64_t>(rows, device, at::kLong, rows.sizes(), "the staged continuations");
    a.copies_stride = rows.size(1);
    a.copy_tokens = static_cast<int>(rows.size(1) - 1);
    a.since = data<const int64_t>(since, device, at::kLong, {rows.size(0)}, "the copies' first positions");
    TORCH_CHECK(breaks > 0, "DSpark layout: how often a copy ends");
    a.copy_break = static_cast<float>(breaks);
    a.copy_price = static_cast<float>(price_of_copies);
  }
  TORCH_CHECK(staged.size(0) >= 3, "DSpark layout: the staged frame");
  a.staged = data<const int64_t>(staged, device, at::kLong, {staged.size(0), lanes}, "the staged frame");
  a.scratch = scratch;
  const auto& [ids, positions, valid, token_req, owners] = frame;
  const int64_t most = sizes.back();
  a.ids = data<int64_t>(ids, device, at::kLong, {most}, "ids");
  a.positions = data<int64_t>(positions, device, at::kLong, {most}, "positions");
  a.valid = data<bool>(valid, device, at::kBool, {most}, "valid");
  a.token_req = data<int>(token_req, device, at::kInt, {most}, "the rows' lanes");
  a.owners = data<int64_t>(owners, device, at::kLong, {most}, "the rows' slots");
  a.qsl = data<int>(qsl, device, at::kInt, {lanes + 1}, "the lanes' first rows");
  a.row_of = data<int64_t>(row_of, device, at::kLong, {lanes * (depth + 1)}, "the output rows");
  a.kept = data<int64_t>(kept, device, at::kLong, {lanes, depth}, "the kept drafts");
  a.flags = data<bool>(flags, device, at::kBool, {count}, "the row counts' flags");
  if (post) {
    const auto& [host, frames] = *post;
    TORCH_CHECK(host.is_cpu() && host.is_pinned() && host.scalar_type() == at::kLong && host.is_contiguous() &&
                    host.numel() == kPosted + 1, "DSpark layout: pinned host memory of ", kPosted + 1, " words");
    a.post = static_cast<int64_t*>(host.data_ptr());
    a.frames = data<int64_t>(frames, device, at::kLong, {1}, "the count of frames");
  }
  if (steady) {
    TORCH_CHECK(staged.size(0) > kRejectRow, "DSpark layout: steady confidences need the lanes' flags");
    a.steady = data<const float>(*steady, device, at::kFloat, {lanes, own}, "the steady confidences");
  }
  a.price = static_cast<float>(price);
  a.sizes = static_cast<int>(count);
  a.forced = static_cast<int>(forced);
  a.lanes = static_cast<int>(lanes);
  a.own = static_cast<int>(own);
  a.depth = static_cast<int>(depth);
  C10_CUDA_CHECK(layout(a, stream_of(device)));
}

void fill(int (&to)[kMaxLanes], const std::vector<int64_t>& from, size_t lanes, const char* name) {
  TORCH_CHECK(from.size() == lanes, "DSpark round: one of the ", name, " a lane");
  for (size_t i = 0; i < lanes; ++i) {
    TORCH_CHECK(from[i] >= std::numeric_limits<int>::min() && from[i] <= std::numeric_limits<int>::max(),
                "DSpark round: ", name, " are 32-bit");
    to[i] = static_cast<int>(from[i]);
  }
}

void run_accept(const Tensor& packets, const Tensor& drafts, const std::optional<Tensor>& sampled, Tensor staged, Tensor counts,
                const std::vector<int64_t>& rooms, const std::vector<int64_t>& picks, const std::vector<int64_t>& stops,
                const std::vector<int64_t>& ends, int64_t expert_row, int64_t expert_flag) {
  TORCH_CHECK(staged.is_cuda() && staged.dim() == 2 && packets.dim() == 2 && drafts.dim() == 2, "DSpark round: CUDA operands");
  const auto device = staged.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t world = packets.size(0), stride = packets.size(1), bucket = staged.size(1), block = drafts.size(1) + 1;
  const int64_t lanes = static_cast<int64_t>(rooms.size());
  TORCH_CHECK(world >= 1 && world <= kMaxWorld && lanes >= 1 && lanes <= bucket && bucket <= kMaxLanes && block <= kMaxBlock &&
                  lanes * block <= kThreads,
              "DSpark round: ", lanes, " lanes of ", bucket, " with blocks of ", block, " on ", world, " ranks");
  TORCH_CHECK(stride == (2 * bucket * block + 1) * kPacketWords, "DSpark round: a packet of the frame's rows");
  TORCH_CHECK(ends.size() <= kMaxEnds, "DSpark acceptance compares at most ", kMaxEnds, " end tokens");
  Accept a{};
  a.packets = data<const float>(packets, device, at::kFloat, {world, stride}, "the packets");
  TORCH_CHECK(drafts.device() == device && drafts.scalar_type() == at::kLong && drafts.size(0) >= lanes &&
                  (drafts.stride(1) == 1 || block <= 2) && drafts.stride(0) >= block - 1,
              "DSpark round: drafts must be INT64 rows on one CUDA device");
  a.drafts = static_cast<const int64_t*>(drafts.data_ptr());
  a.draft_stride = drafts.stride(0);
  a.staged = data<int64_t>(staged, device, at::kLong, {staged.size(0), bucket}, "the staged frame");
  a.counts = data<int64_t>(counts, device, at::kLong, {lanes}, "the counts");
  TORCH_CHECK(staged.size(0) >= 5 && expert_row < staged.size(0) && (expert_row < 0 || expert_row >= 5),
              "DSpark round: the staged frame's rows");
  fill(a.room, rooms, rooms.size(), "rooms");
  fill(a.pick, picks, rooms.size(), "picks");
  fill(a.stop, stops, rooms.size(), "stop masks");
  int64_t picked = 0;
  for (int64_t i = 0; i < lanes; ++i) {
    TORCH_CHECK(a.pick[i] >= kFrameDraw, "DSpark round: a lane's pick");
    picked += a.pick[i] >= 0;
  }
  for (int64_t i = 0; i < lanes; ++i) TORCH_CHECK(a.pick[i] < picked, "DSpark round: picks index the drawn lanes");
  TORCH_CHECK((picked > 0) == sampled.has_value(), "DSpark round: draws belong to the lanes that pick them");
  if (sampled) a.sampled = data<const int64_t>(*sampled, device, at::kLong, {picked * block}, "the drawn tokens");
  for (size_t e = 0; e < ends.size(); ++e) {
    TORCH_CHECK(ends[e] >= 0 && ends[e] < 1 << 24, "DSpark round: end tokens are vocabulary ids");
    a.end[e] = static_cast<int>(ends[e]);
  }
  a.ends = static_cast<int>(ends.size());
  a.stride = stride;
  a.world = static_cast<int>(world);
  a.lanes = static_cast<int>(lanes);
  a.bucket = static_cast<int>(bucket);
  a.block = static_cast<int>(block);
  a.expert_row = static_cast<int>(expert_row);
  a.expert_flag = expert_flag;
  C10_CUDA_CHECK(accept(a, stream_of(device)));
}

using State = std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>;  // partial, committed, kept partials, kept positions, error
using History = std::tuple<Tensor, Tensor, Tensor, Tensor>;        // history, kept histories, kept rows, error
using Rings = std::tuple<Tensor, Tensor, Tensor, int64_t>;         // addresses, backup, saved positions, ring rows
using Frame = std::tuple<Tensor, Tensor, Tensor, Tensor>;          // its slots, its requests' slots, all pages, its pages

void run_commit(const Tensor& slots, const Tensor& counts, const std::optional<Frame>& frame, const History& hash,
                const std::vector<State>& states, const Rings& rings) {
  TORCH_CHECK(slots.is_cuda() && slots.dim() == 1, "DSpark round: CUDA slots");
  const auto device = slots.device();
  const c10::cuda::CUDAGuard guard(device);
  const int64_t lanes = slots.size(0);
  TORCH_CHECK(lanes >= 1 && lanes <= 1024 && states.size() <= kMaxStates, "DSpark round: the commit's lanes and states");
  Commit a{};
  a.slots = data<const int64_t>(slots, device, at::kLong, {lanes}, "the commit's slots");
  a.counts = data<const int64_t>(counts, device, at::kLong, {lanes}, "the commit's counts");
  const auto& [history, histories, kept_rows, error] = hash;
  TORCH_CHECK(histories.dim() == 3 && histories.size(1) >= 3, "DSpark round: kept histories [slots + 1, J, 4]");
  const int64_t all = histories.size(0), J = histories.size(1), rows = J - 2;
  if (frame) {
    const auto& [next, requests, pages, tables] = *frame;
    TORCH_CHECK(pages.dim() == 2 && pages.size(1) <= 1 << 20, "DSpark round: page tables [slots + 1, pages]");
    a.page_count = static_cast<int>(pages.size(1));
    a.next = data<const int64_t>(next, device, at::kLong, {lanes}, "the frame's slots");
    a.requests = data<int>(requests, device, at::kInt, {lanes}, "the requests' slots");
    a.pages = data<const int>(pages, device, at::kInt, {all, a.page_count}, "the page tables");
    a.tables = data<int>(tables, device, at::kInt, {lanes, a.page_count}, "the requests' page tables");
  }
  a.history = data<int64_t>(history, device, at::kLong, {all, 4}, "the histories");
  a.histories = data<const int64_t>(histories, device, at::kLong, {all, J, 4}, "the kept histories");
  a.kept_rows = data<const int64_t>(kept_rows, device, at::kLong, {all}, "the slots' kept rows");
  a.error = data<int>(error, device, at::kInt, {1}, "the Engram status");
  for (const auto& [partial, committed, kept, positions, word] : states) {
    C2& s = a.state[a.states++];
    s.partial = quads<float>(partial, device, at::kFloat, {all, 2, kLatent}, "a state's partials");
    s.committed = data<int64_t>(committed, device, at::kLong, {all}, "a state's positions");
    s.kept = quads<const float>(kept, device, at::kFloat, {all, J, 2, kLatent}, "a state's kept partials");
    s.positions = data<const int64_t>(positions, device, at::kLong, {all, J}, "a state's kept positions");
    s.error = data<int>(word, device, at::kInt, {1}, "a state's status");
  }
  const auto& [addresses, backup, saved, ring_rows] = rings;
  TORCH_CHECK(addresses.dim() == 1 && backup.dim() == 4 && backup.size(3) % 4 == 0 && ring_rows > rows, "DSpark round: the rings");
  const int64_t layers = addresses.size(0), words = backup.size(3);
  a.rings = data<const int64_t>(addresses, device, at::kLong, {layers}, "the rings' addresses");
  a.backup = reinterpret_cast<const uint4*>(quads<const int>(backup, device, at::kInt, {layers, all, rows, words}, "the rings' backup"));
  a.saved = data<const int64_t>(saved, device, at::kLong, {all, rows}, "the backup's positions");
  a.lanes = static_cast<int>(lanes);
  a.slot_count = static_cast<int>(all - 1);
  a.J = static_cast<int>(J);
  a.layers = static_cast<int>(layers);
  a.ring_rows = static_cast<int>(ring_rows);
  a.row_quads = static_cast<int>(words / 4);
  C10_CUDA_CHECK(commit(a, stream_of(device)));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("finish", &run_finish);
  m.def("layout", [](const Tensor& drafts, const Tensor& confidence, const std::optional<Copies>& copies, const Tensor& staged,
                     int64_t scratch, const std::vector<int64_t>& sizes, double price, int64_t forced, const Rows& frame,
                     Tensor qsl, Tensor row_of, Tensor kept, Tensor flags, const std::optional<Post>& post) {
    run_layout(drafts, confidence, copies, staged, scratch, sizes, price, forced, frame, qsl, row_of, kept, flags, post, {});
  });
  m.def("layout", &run_layout);
  m.def("accept", &run_accept);
  m.def("commit", &run_commit);
  m.attr("PARTS") = kParts;
  m.attr("POSTED") = kPosted;
  m.attr("FOUND_BYTES") = static_cast<int64_t>(sizeof(Found));
}
