"""Eight-V100 rank-local Q/weight exchange benchmark with exact raw mapping."""

import argparse
import ctypes
from hashlib import file_digest
from math import isfinite
import json
import os
from pathlib import Path
import stat
from time import perf_counter_ns


WORLD = 8
GROUP = 32
HEADS = 4
TOKENS = (128, 255, 256, 257, 1024, 4096, 8192)
METHODS = ("gather", "alltoall", "xor")
ORDER = (*METHODS, *reversed(METHODS))
SDK = "05adb434bd30d298eb408a72420b0496ee05f8e3"
VERSIONS = (23203, 23206)
CUTOFF = 262144
POISON_BITS = 0x7F01
TIMING_SCOPE = "input pack, transport and output reorder with off-clock preallocated, poisoned receives"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def rows(tokens, rank):
    groups = -(-tokens // (WORLD * GROUP))
    return tuple((g * WORLD + rank) * GROUP + lane for g in range(groups) for lane in range(GROUP))


def describe():
    return {"world": WORLD, "row_group": GROUP, "heads_per_rank": HEADS, "order": ORDER,
            "cases": [{"tokens": t, "padded_rows": WORLD * len(rows(t, 0)),
                       "destination_rows": len(rows(t, 0))} for t in TOKENS],
            "allowed_native_nccl_versions": VERSIONS, "stock_small_capacity": CUTOFF,
            "timing_scope": TIMING_SCOPE}


def mapped_symbol(function):
    addr = ctypes.cast(function, ctypes.c_void_p).value
    for line in Path("/proc/self/maps").read_text().splitlines():
        row = line.split(maxsplit=5)
        if len(row) != 6 or "x" not in row[1]:
            continue
        begin,end = (int(value, 16) for value in row[0].split("-"))
        if begin <= addr < end:
            path = Path(row[5])
            info = path.stat()
            require(path.is_absolute() and path == path.resolve(strict=True)
                    and stat.S_ISREG(info.st_mode) and int(row[4]) == info.st_ino,
                    "NCCL symbol escaped the exact mapped executable")
            return {"mapped_path": str(path), "mapped_inode": info.st_ino, "stat_device": info.st_dev,
                    "maps_device": row[3], "bytes": info.st_size}
    raise RuntimeError("NCCL symbol did not map executable bytes")


def executable_module(path):
    require(path == path.resolve(strict=True), "small-gather extension path is aliased")
    info = path.stat()
    require(stat.S_ISREG(info.st_mode), "small-gather provider is not a regular DSO")
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        row = line.split(maxsplit=5)
        if len(row) == 6 and row[5] == str(path) and "x" in row[1] and int(row[4]) == info.st_ino:
            mapped.add(row[3])
    require(len(mapped) == 1, "stock small-gather provider has no owned executable mapping")
    return {"mapped_path":str(path),"mapped_inode":info.st_ino,"stat_device":info.st_dev,
            "maps_device":mapped.pop(),"bytes":info.st_size}


def stock_mailbox(comm):
    from tensorfold.cuda.small_gather import _bus, extension

    active = comm.small_gather
    require(active is not None and type(comm.small_gather_bytes) is int and comm.small_gather_bytes == CUTOFF,
            "production stock small-gather mailbox did not activate at its exact cutoff")
    module = extension()
    require(type(active) is module.SmallGather and module.SmallGather.max_capacity == CUTOFF,
            "wrong active stock SmallGather provider or ABI")
    return {"pci":list(_bus(active.pci_bus_id())),"cutoff_bytes":comm.small_gather_bytes,
            "library":executable_module(Path(module.__file__))}


def alltoall_provider(comm, version):
    get = comm.lib.ncclGetVersion
    get.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get.restype = ctypes.c_int
    actual = ctypes.c_int()
    comm._check(get(ctypes.byref(actual)))
    require(actual.value == version and version in VERSIONS, "wrong verified native NCCL version")
    function = comm.lib.ncclAlltoAll
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                         ctypes.c_void_p, ctypes.c_void_p]
    function.restype = ctypes.c_int
    mapped = mapped_symbol(function)
    symbols = ("ncclCommInitRank", "ncclAllGather", "ncclSend", "ncclRecv", "ncclGroupStart", "ncclGroupEnd")
    require(mapped == mapped_symbol(get)
            and all(mapped == mapped_symbol(getattr(comm.lib,name)) for name in symbols),
            "NCCL communicator and collectives resolve to different DSOs")
    if comm.rank == 0:
        fd = os.open(mapped["mapped_path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            before = os.fstat(source.fileno())
            require((before.st_dev, before.st_ino, before.st_size) ==
                    (mapped["stat_device"], mapped["mapped_inode"], mapped["bytes"]),
                    "bound DSO changed before read")
            digest = file_digest(source, "sha256").hexdigest()
            after = os.fstat(source.fileno())
            require((after.st_ino, after.st_size, after.st_ctime_ns, after.st_mtime_ns) ==
                    (before.st_ino, before.st_size, before.st_ctime_ns, before.st_mtime_ns),
                    "bound DSO changed while read")
        mapped["sha256"] = digest
    return function, {"version": actual.value, **mapped}


def all_to_all(torch, comm, function, send, recv):
    from tensorfold.cuda.comm import _DTYPES

    with comm._close_lock:
        comm._buffer(send)
        comm._buffer(recv)
        require(send.shape == recv.shape and send.shape[0] == WORLD and send.dtype == recv.dtype == torch.float16
                and send.untyped_storage().data_ptr() != recv.untyped_storage().data_ptr(),
                "all-to-all must borrow two distinct exact destination/source-major FP16 buffers")
        stream = torch.cuda.current_stream(comm.device).cuda_stream
        comm._check(function(send.data_ptr(), recv.data_ptr(), send[0].numel(), _DTYPES[send.dtype], comm.comm, stream))


def packet(torch, identity, source, tokens, visit=0):
    """FP16 payload with injective row/source tags and explicit signed zeros."""
    active = identity < tokens
    device = identity.device
    i = identity[:,None,None]
    h = torch.arange(HEADS,device=device)[None,:,None]
    d = torch.arange(128,device=device)[None,None,:]
    q = (((i*37 + h*79 + d*11 + source*123) & 1023) | 0x3400).to(torch.int16)
    tag = 0x3800 + source + (visit << 3)
    q[:,0,0] = tag
    q[:,0,1] = (identity & 1023) | 0x3400
    q[:,0,2] = (identity >> 10) | 0x3400
    q[:,1,0] = -32768
    q[:,2,0] = 0
    zero = torch.where(((identity + source) & 1) != 0, -32768, 0)
    w = torch.stack((torch.full_like(identity,tag), (identity & 1023)|0x3400,
                     (identity >> 10)|0x3400, zero),dim=1).to(torch.int16)
    q[~active] = 0
    w[~active] = 0
    return q.view(torch.float16),w.view(torch.float16)


def prepare_receive(torch, method, q, w, stream):
    groups = -(-q.shape[0] // (WORLD * GROUP))
    shape = (WORLD, groups * WORLD * GROUP) if method == "gather" else (WORLD, groups, GROUP)
    begin = perf_counter_ns()
    receivers = tuple(tensor.new_empty(shape + tuple(tensor.shape[1:])) for tensor in (q,w))
    allocated = perf_counter_ns()
    for value in receivers:
        value.view(torch.int16).fill_(POISON_BITS)
    stream.synchronize()
    prepared = perf_counter_ns()
    return receivers, {"allocation_submit_ns":allocated-begin, "poison_and_fence_ns":prepared-allocated,
                       "bytes":sum(value.numel()*value.element_size() for value in receivers)}


def verify_receive_writes(torch, receivers):
    require(len(receivers) == 2 and all(value.numel() > 0 for value in receivers),
            "actual Q and weight receive allocations are required")
    for value in receivers:
        require(not torch.any(value.view(torch.int16) == POISON_BITS),
                "exchange did not overwrite the whole receive payload, including padding")


def exchange(torch, comm, function, method, q, w, receivers, mark=lambda: None):
    tokens = q.shape[0]
    groups = -(-tokens // (WORLD * GROUP))
    padded = groups * WORLD * GROUP
    pad = padded - tokens

    def stage(tensor):
        send = torch.cat((tensor, tensor.new_zeros((pad,) + tuple(tensor.shape[1:])))) if pad else tensor.contiguous()
        if method == "gather":
            return send
        return send.view(groups, WORLD, GROUP, *tensor.shape[1:]).transpose(0, 1).contiguous()

    def reorder(full, stem):
        trailing = stem.shape[1:]
        if method == "gather":
            mine = full.view(WORLD, groups, WORLD, GROUP, *trailing)[:, :, comm.rank]
        else:
            mine = full
        axes = (1, 2, 0) + tuple(range(3, mine.ndim))
        return mine.permute(axes).reshape(groups * GROUP, WORLD * HEADS, *trailing[1:])

    def one(operand, recv):
        send = stage(operand)
        mark()
        if method == "gather":
            comm.all_gather(send, recv)
        else:
            all_to_all(torch, comm, function, send, recv)
        mark()
        out = reorder(recv, operand)
        if operand is w:
            out = out.contiguous()
        mark()
        return out

    # The stock path stages, gathers and reorders Q before preparing W,
    # in select_rows_split order. Only receive allocation is outside
    # the timing boundary. The pack and reorder temporaries are allocated,
    # passed and consumed on one stream with its ordered reuse guarantee.
    if method in ("gather", "alltoall"):
        return one(q,receivers[0]), one(w,receivers[1])
    require(method == "xor", "unknown experimental method")
    operands = (q, w)
    send = tuple(stage(tensor) for tensor in operands)
    recv = receivers
    mark()
    rank = comm.rank
    for a, b in zip(send, recv, strict=True):
        b[rank].copy_(a[rank])
    for mask in range(1, WORLD):
        peer = rank ^ mask
        comm.exchange([a[peer] for a in send], [b[peer] for b in recv], peer)
    mark()
    mine_q, mine_w = (reorder(full, stem) for full, stem in zip(recv, operands, strict=True))
    out = (mine_q, mine_w.contiguous())
    mark()
    return out


def tied_selection(torch, q, w, identity, tokens, ratio):
    from tensorfold.families.deepseek_v4.cuda.kernels import attention_ops as ops

    # Identical columns force a real top-k tie, with invalid padded rows and
    # causal lists both below and above 512 (first=1007, ratio=2).
    keys = torch.full((768 if ratio == 2 else 1536,128), 0.125, dtype=q.dtype, device=q.device)
    scores = torch.mm(q.flatten(0,1),keys.T).view(q.shape[0],WORLD*HEADS,keys.shape[0])
    combined = torch.empty(q.shape[0],keys.shape[0],dtype=q.dtype,device=q.device)
    ops._pf_combine[(len(identity),ops.triton.cdiv(keys.shape[0],1024))](
        scores,w,combined,keys.shape[0],combined.stride(0),GROUPS=WORLD,BLOCK=1024,num_warps=4)
    out = torch.empty(len(identity),512,dtype=torch.int32,device=q.device)
    positions = identity + 1007
    valid = identity < tokens
    ops.index_topk(out,combined,positions,valid,ratio,512)
    choices = torch.arange(512,dtype=torch.int32,device=q.device)[None,:]
    expected = torch.where(valid[:,None] & (choices < (positions[:,None]+1)//ratio),choices,-1)
    raw = combined.view(torch.int16)
    require(torch.equal(out,expected) and torch.isfinite(combined).all()
            and torch.equal(combined,combined[:,:1].expand_as(combined))
            and torch.all(combined[valid] > 0) and torch.all(raw[~valid] == 0),
            "lost a positive live tie, exact causal ordering or zero padding")
    return out,raw


def verify_packets(torch, device, rank, tokens, visit, observed):
    identity = torch.tensor(rows(tokens,rank),device=device,dtype=torch.int64)
    sources = [packet(torch,identity,peer,tokens,visit) for peer in range(WORLD)]
    expect = tuple(torch.cat(tuple(source[i] for source in sources),dim=1) for i in range(2))
    for actual,expected in zip(observed,expect,strict=True):
        require(torch.equal(actual.view(torch.int16),expected.view(torch.int16)),
                "wrong visit, rank, head, row or signed-zero bits")
    return identity,expect


def check_case(torch, comm, function, method, tokens, q, w, stream):
    stream.synchronize()
    receives,_ = prepare_receive(torch,method,q,w,stream)
    operands = exchange(torch,comm,function,method,q,w,receives)
    stream.synchronize()
    verify_receive_writes(torch,receives)
    identity,expect = verify_packets(torch,comm.device,comm.rank,tokens,0,operands)
    if tokens == 257:
        for ratio in (1,2):
            got = tied_selection(torch,*operands,identity,tokens,ratio)
            reference = tied_selection(torch,*expect,identity,tokens,ratio)
            require(all(torch.equal(a,b) for a,b in zip(got,reference,strict=True)),
                    "same-map score or selection drifted at a real tie")


def timed(torch, comm, function, method, q, w, stream, receivers, *, profile=False):
    torch.cuda.reset_peak_memory_stats(comm.device)
    baseline = torch.cuda.memory_allocated(comm.device)
    phases = (3 if method == "xor" else 6) if profile else 1
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(phases + 1)]
    counter = iter(marks[1:])
    begin = perf_counter_ns()
    marks[0].record(stream)
    if profile:
        value = exchange(torch, comm, function, method, q, w, receivers, lambda: next(counter).record(stream))
    else:
        value = exchange(torch, comm, function, method, q, w, receivers)
        marks[-1].record(stream)
    submitted = perf_counter_ns()
    marks[-1].synchronize()
    end = perf_counter_ns()
    peak = torch.cuda.max_memory_allocated(comm.device)
    report = {"begin_ns": begin, "submitted_ns": submitted, "end_ns": end,
              "cuda_elapsed_ms": marks[0].elapsed_time(marks[-1]),
              "allocator_increment_bytes": peak - baseline}
    if profile:
        intervals = [a.elapsed_time(b) for a, b in zip(marks[:-1], marks[1:], strict=True)]
        report["cuda_phase_ms"] = [sum(intervals[phase::3]) for phase in range(3)]
    return report,value


def worker(rank, out, port, version, blocks):
    import torch
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    comm = None
    primary = None
    errors = []
    try:
        comm = open_comm(rank,WORLD,"127.0.0.1",port,backend="nccl",timeout_s=90)
        mailbox = stock_mailbox(comm)
        function,library = alltoall_provider(comm,version)
        stream = torch.cuda.Stream(device=comm.device)
        samples, profiles = [], []
        visit = 0

        def sample(tokens, method, tag, *, profile=False):
            nonlocal visit
            visit += 1
            q,w = packet(torch,torch.arange(tokens,device=comm.device),rank,tokens,visit)
            stream.synchronize()
            receives,setup = prepare_receive(torch,method,q,w,stream)
            comm.ready(tag,every=2,timeout=90)
            report,value = timed(torch,comm,function,method,q,w,stream,receives,profile=profile)
            verify_receive_writes(torch,receives)
            verify_packets(torch,comm.device,rank,tokens,visit,value)
            return {"tokens":tokens,"method":method,"validated_visit":visit,"receive_setup":setup,**report}

        with torch.inference_mode(), torch.cuda.stream(stream):
            for tokens in TOKENS:
                q,w = packet(torch,torch.arange(tokens,device=comm.device),rank,tokens)
                for method in METHODS:
                    check_case(torch,comm,function,method,tokens,q,w,stream)
            stream.synchronize()
            comm.ready("all-exchanges-exact",every=2,timeout=90)
            for tokens in TOKENS:
                q,w = packet(torch,torch.arange(tokens,device=comm.device),rank,tokens)
                for method in ORDER:
                    stream.synchronize()
                    receives,_ = prepare_receive(torch,method,q,w,stream)
                    warm = exchange(torch,comm,function,method,q,w,receives)
                    stream.synchronize()
                    verify_receive_writes(torch,receives)
                    del warm,receives
                for block in range(blocks):
                    order = tuple(ORDER[(i+block)%len(ORDER)] for i in range(len(ORDER)))
                    for offset,method in enumerate(order):
                        measured = sample(tokens,method,f"rows-{tokens}-{block}-{offset}")
                        samples.append({"block":block,"offset":offset,**measured})
                for method in METHODS:
                    profiles.append(sample(tokens,method,f"profile-{tokens}-{method}",profile=True))
        receipt = {"rank":rank,"pid":os.getpid(),"library":library,
                   "stock_mailbox":mailbox,
                   "stock_transports":[{"tokens":tokens,"q":"small" if WORLD*len(rows(tokens,rank))*1024
                                                            <= comm.small_gather_bytes else "nccl",
                                         "w":"small" if WORLD*len(rows(tokens,rank))*8
                                                            <= comm.small_gather_bytes else "nccl"} for tokens in TOKENS],
                   "measured":samples,"profiles_outside_timing":profiles,"mapped_exact_and_ties":True}
    except BaseException as problem:
        primary = problem
    if comm is not None:
        try:
            comm.close(abort=primary is not None)
        except BaseException as failure:
            errors.append(failure)
    raise_failures(primary,errors)
    with (out/f"rank-{rank}.json").open("x") as stream:
        json.dump(receipt,stream,sort_keys=True,allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe",action="store_true")
    parser.add_argument("--nccl-version",type=int,choices=VERSIONS)
    parser.add_argument("--port",type=int)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--blocks",type=int,default=5)
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(describe(),sort_keys=True))
        return
    if args.out is None or not args.out.is_absolute() or args.port is None or not 1024<=args.port<=65535 or (
            args.nccl_version is None or not 3<=args.blocks<=12):
        parser.error("explicit CUDA library revision, private rendezvous port, fresh output and 3–12 blocks required")
    require(os.environ.get("TF_SMALL_GATHER_BYTES") == str(CUTOFF),
            "preserve the production stock small gather cutoff")
    import torch

    require(torch.cuda.device_count() == WORLD and torch.version.cuda == "12.9" and torch.version.git_version == SDK
            and all(torch.cuda.get_device_capability(rank) == (7,0)
                    and "V100" in torch.cuda.get_device_name(rank) for rank in range(WORLD)),
            "this component requires the exact eight-V100 pinned CUDA stack")
    args.out.mkdir(mode=0o700)
    torch.multiprocessing.spawn(worker, args=(args.out,args.port,args.nccl_version,args.blocks),nprocs=WORLD)
    data = [json.loads((args.out/f"rank-{rank}.json").read_bytes()) for rank in range(WORLD)]
    require(len({x["pid"] for x in data}) == WORLD and [x["rank"] for x in data] == list(range(WORLD))
            and all(x["mapped_exact_and_ties"] is True for x in data),"incomplete native ranks")
    names = set(data[0]["library"])-{"sha256"}
    require(all(all(receipt["library"][key] == data[0]["library"][key] for key in names) for receipt in data),
            "ranks loaded different NCCL incarnations")
    expected_transports = [{"tokens":tokens,"q":"small" if tokens <= 256 else "nccl","w":"small"} for tokens in TOKENS]
    require(all(receipt["stock_transports"] == expected_transports for receipt in data)
            and all(receipt["stock_mailbox"]["cutoff_bytes"] == CUTOFF
                    and receipt["stock_mailbox"]["library"] == data[0]["stock_mailbox"]["library"] for receipt in data)
            and len({tuple(receipt["stock_mailbox"]["pci"]) for receipt in data}) == WORLD,
            "stock small-gather boundary, executable identity or physical rank cohort differs")
    expected = [(tokens,block,offset,ORDER[(offset+block)%len(ORDER)])
                for tokens in TOKENS for block in range(args.blocks) for offset in range(len(ORDER))]
    require(all([(row["tokens"],row["block"],row["offset"],row["method"]) for row in rank["measured"]] == expected
                for rank in data), "native arm chronology differs")
    require(all(0 < row["begin_ns"] <= row["submitted_ns"] <= row["end_ns"]
                and isfinite(row["cuda_elapsed_ms"]) and row["cuda_elapsed_ms"] >= 0
                and row["allocator_increment_bytes"] >= 0
                for rank in data for row in rank["measured"]), "invalid native timing receipt")
    profile_order = [(tokens,method) for tokens in TOKENS for method in METHODS]
    require(all([(row["tokens"],row["method"]) for row in rank["profiles_outside_timing"]] == profile_order
                for rank in data), "native profile chronology differs")
    visits = list(range(1,len(expected)+len(profile_order)+1))
    require(all(sorted(row["validated_visit"] for row in rank["measured"]+rank["profiles_outside_timing"]) == visits
                for rank in data), "did not validate every exact timed/profiled visit")
    require(all(type(row["receive_setup"]["allocation_submit_ns"]) is int
                and row["receive_setup"]["allocation_submit_ns"] >= 0
                and type(row["receive_setup"]["poison_and_fence_ns"]) is int
                and row["receive_setup"]["poison_and_fence_ns"] >= 0
                and row["receive_setup"]["bytes"] ==
                    len(rows(row["tokens"],rank["rank"])) * WORLD * (1024 + 8)
                    * (WORLD if row["method"] == "gather" else 1)
                for rank in data for row in rank["measured"]+rank["profiles_outside_timing"]),
            "off-clock receive setup does not match actual wrapped payload")
    stop = []
    for visit in zip(*(rank["measured"] for rank in data),strict=True):
        source = visit[0]
        stop.append({k:source[k] for k in ("tokens","block","offset","method")} |
                    {"wall_ns":max(x["end_ns"] for x in visit)-min(x["begin_ns"] for x in visit),
                     "slowest_cuda_path_ms":max(x["cuda_elapsed_ms"] for x in visit)})
    with (args.out/"summary.json").open("x") as stream:
        json.dump({"scope":"eight-rank model-free Q/weight exchange","plan":describe(),
                   "mapped_nccl":data[0]["library"],"critical_spans":stop},stream,sort_keys=True,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
