"""One rank of tests/cuda/test_sm70_small_gather.py:
``python small_gather_worker.py RANK WORLD PORT SEED REPLAYS WIDE GATHER128``.

Runs with one visible GPU and P1_SMALL_GATHER_BYTES set by the parent; prints one
JSON report line. SEED < 0 keeps the fresh generation sequence; otherwise every
rank seeds the same last generation (near wrap) before its first gather. WIDE=1
opens the bulk mailbox for FP32 sums too (``fp32_rows``) and checks all_reduce_rows_f32. GATHER128 > 0 opens the
gather on 128-byte lines for that many bytes: the gathers of multiples of 8 bytes then run on it.
"""

import json
import sys

import torch

from providerone.cuda.comm import NCCL

DTYPES = ("float16", "float32", "int64")
HIER128 = (96, 5120, 320)  # mailbox of 128-byte lines: 96 x 5120 FP32 partials, 320 x 5120 FP16 parts


def fill(out, rank, salt):
    """Deterministic per-(rank, salt) bytes on device (any float bits, NaN/Inf included)."""
    raw = out.reshape(-1).view(torch.uint8)
    index = torch.arange(raw.numel(), device=out.device, dtype=torch.int64)
    if not torch.is_tensor(salt):
        salt = torch.tensor(salt, device=out.device, dtype=torch.int64)
    value = (index * 2654435761 + salt * 40503 + rank * 7919 + 12345) % 1000003
    raw.copy_((value ^ (value >> 7)).to(torch.uint8))


def main():
    rank, world, port, seed, replays, wide, gather128 = (int(value) for value in sys.argv[1:8])
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    comm = NCCL()
    comm.open(rank, world, "127.0.0.1", port, row_reduce=True, fp32_rows=bool(wide), hier128=HIER128,
              gather128=gather128)
    small = comm.small_gather
    report = {"rank": rank, "enabled": small is not None, "capacity": comm.small_gather_bytes, "errors": []}
    if small is None:
        comm.close()
        print(json.dumps(report), flush=True)
        return
    if seed >= 0:
        small.seed_generation(seed)
    capacity = comm.small_gather_bytes

    def gather(send, recv, custom):
        saved = comm.small_gather
        comm.small_gather = saved if custom else None
        try:
            comm.all_gather(send, recv)
        finally:
            comm.small_gather = saved

    def same(a, b):
        return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))

    # Eager: bitwise equal to NCCL and the oracle, including in place and offset storage.
    sizes = (8, 12, 16, 100, 128, 4096, 51200, capacity, capacity + 8, *([gather128, gather128 + 8] if gather128 else []))
    cases = 0
    for name in DTYPES:
        dtype = getattr(torch, name)
        size = torch.empty((), dtype=dtype).element_size()
        for nbytes in sizes:
            if nbytes % size:
                continue
            count = nbytes // size
            salt = DTYPES.index(name) * 1000 + sizes.index(nbytes)
            send = torch.empty(count, dtype=dtype, device=device)
            fill(send, rank, salt)
            want = torch.empty((world, count), dtype=dtype, device=device)
            for peer in range(world):
                fill(want[peer], peer, salt)
            custom = torch.zeros(world * count, dtype=dtype, device=device)
            nccl = torch.zeros_like(custom)
            gather(send, custom, True)
            gather(send, nccl, False)
            inplace = torch.zeros_like(custom)
            inplace[rank * count:(rank + 1) * count].copy_(send)
            gather(inplace[rank * count:(rank + 1) * count], inplace, True)
            big = torch.zeros(world * count + 1, dtype=dtype, device=device)
            shifted = torch.zeros(count + 1, dtype=dtype, device=device)
            shifted[1:].copy_(send)
            gather(shifted[1:], big[1:], True)
            for label, got in (("custom", custom), ("nccl", nccl), ("inplace", inplace), ("offset", big[1:])):
                if not same(got, want):
                    report["errors"].append(f"eager {label} {name} {nbytes}B")
            cases += 1
    torch.cuda.synchronize()
    report["eager_cases"] = cases

    # One captured graph of mixed calls (one above capacity stays NCCL), replayed with varying data.
    plan = [("float32", 5 * 2560), ("int64", 1), ("float16", 1001), ("float32", capacity // 4),
            ("float32", capacity // 4 + 2)]
    counter = torch.zeros((), dtype=torch.int64, device=device)
    sends = [torch.empty(count, dtype=getattr(torch, name), device=device) for name, count in plan]
    recvs = [torch.empty(world * count, dtype=getattr(torch, name), device=device) for name, count in plan]

    def body():
        counter.add_(1)
        for send, recv in zip(sends, recvs):
            fill(send, rank, counter)
            comm.all_gather(send, recv)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        body()
    counter.zero_()
    bad = torch.zeros((), dtype=torch.int64, device=device)
    wants = [torch.empty((world, count), dtype=getattr(torch, name), device=device) for name, count in plan]
    for replay in range(1, replays + 1):
        graph.replay()
        salt = torch.tensor(replay, device=device)
        for recv, want in zip(recvs, wants):
            for peer in range(world):
                fill(want[peer], peer, salt)
            bad += (recv.view(torch.uint8) != want.reshape(-1).view(torch.uint8)).any().to(torch.int64)
    torch.cuda.synchronize()
    if int(bad):
        report["errors"].append(f"graph: {int(bad)} mismatching gathers over {replays} replays")
    report["graph_replays"] = replays
    del graph

    # Rows of which only the first bytes count: those arrive, the others stay as they were; every row empty is a call too.
    used_shapes = 0
    for rows, width in ((1, 128), (6, 4096), (32, 8192), (64, 8192), (48, 1024)) if gather128 else ():
        generator = torch.Generator().manual_seed(rows + width)
        for some in (True, False):
            used = torch.randint(0, width // 128 + 1, (rows,), generator=generator, dtype=torch.int32) * 128 * some
            used = used.to(device)
            count = width // 2
            send = torch.empty(rows, count, dtype=torch.float16, device=device)
            fill(send, rank, rows)
            want = torch.full((world, rows, count), 7.0, dtype=torch.float16, device=device)
            sent = torch.arange(count, device=device) * 2 < used[:, None]
            for peer in range(world):
                full = torch.empty_like(send)
                fill(full, peer, rows)
                want[peer][sent] = full[sent]
            got = torch.full_like(want, 7.0)
            if small.gather128_lines(rows, width):
                used_shapes += 1
                comm.all_gather(send, got, used)
                if not same(got, want):
                    report["errors"].append(f"gather of used bytes {rows}x{width} {some}")
            else:
                report["errors"].append(f"gather of used bytes {rows}x{width} refused")
    report["used_shapes"] = used_shapes

    # Row all-reduce: bitwise the gathered partials summed in rank order (FP32), rounded once to FP16;
    # eager at every admitted row count, then captured between gathers and replayed.
    def oracle(part):
        gathered = torch.empty(world * part.numel(), device=device)
        gather(part, gathered, False)
        gathered = gathered.view(world, *part.shape)
        total = gathered[0].clone()
        for peer in range(1, world):
            total = total + gathered[peer]
        return total.half()

    reduced = 0
    for rows in (1, 3, 4, 5, 8, 16, 22, 23, 40):
        generator = torch.Generator(device=device)
        generator.manual_seed(rows * 101 + rank)
        part = torch.randn(rows, 2560, device=device, generator=generator) * (10.0 ** (rows % 5 - 2))
        part[:, ::7] = -0.0
        got = torch.empty(rows, 2560, dtype=torch.float16, device=device)
        if comm.all_reduce_rows(part, got):
            reduced += 1
            if not same(got, oracle(part)):
                report["errors"].append(f"all-reduce {rows} rows")
    report["reduced_shapes"] = reduced
    # Bulk row all-reduce (P1_SMALL_ALLREDUCE_BYTES): the same oracle, called directly at shapes either path admits.
    bulk_shapes = 0
    stream = torch.cuda.current_stream().cuda_stream
    for rows in (5, 16, 40, 46, 64, 120, 160):
        if not small.bulk_chunk_rows(rows, 2560):
            continue
        generator = torch.Generator(device=device)
        generator.manual_seed(rows * 103 + rank)
        part = torch.randn(rows, 2560, device=device, generator=generator) * (10.0 ** (rows % 5 - 2))
        part[:, ::5] = -0.0
        got = torch.empty(rows, 2560, dtype=torch.float16, device=device)
        small.allreduce_bulk(part.data_ptr(), got.data_ptr(), rows, 2560, stream)
        bulk_shapes += 1
        if not same(got, oracle(part)):
            report["errors"].append(f"bulk all-reduce {rows} rows")
    report["bulk_shapes"] = bulk_shapes

    # FP32 bulk row all-reduce: bitwise the gathered partials summed in rank order (acc = x0; acc += x_r, FP32:
    # the Gemma 4 tails' order), with signed zeros, NaN, infinities and subnormals among the partials.
    def oracle32(part):
        gathered = torch.empty(world * part.numel(), device=device)
        gather(part, gathered, False)
        gathered = gathered.view(world, *part.shape)
        total = gathered[0].clone()
        for peer in range(1, world):
            total += gathered[peer]
        return total

    def special(part, rows, salt):
        generator = torch.Generator(device=device)
        generator.manual_seed(salt * 1009 + rank)
        part.copy_(torch.randn(part.shape, device=device, generator=generator) * (10.0 ** (rows % 5 - 2)))
        part[:, 0::11] = -0.0 if rank % 2 else 0.0         # mixed-sign zero columns: the sum's sign follows the order
        part[:, 1::11] = -0.0                              # all-negative zeros stay -0.0
        part[:, 2::11] = 1e-41 * (rank - 3)                # subnormals (no flush to zero on either side)
        if rank == world - 1:
            part[:, 3::22] = float("nan")
            part[:, 4::22] = float("inf")
        if rank == 1:
            part[:, 4::44] = float("-inf")                 # inf + -inf = NaN in some columns
        return part

    f32_shapes = ll32_shapes = 0
    for dims in (2816, 5632):
        for rows in (1, 2, 5, 16, 40, 72, 73):
            part = special(torch.empty(rows, dims, device=device), rows, dims + rows)
            # the low-latency all-reduce into an FP32 output: the same sums (every rank admits the same shapes)
            ll = torch.full((rows, dims), 7.0, device=device)
            if comm.all_reduce_rows_ll(part, ll):
                ll32_shapes += 1
                if not same(ll, oracle32(part)):
                    report["errors"].append(f"LL f32 all-reduce {rows}x{dims}")
            elif small.reduce_lines(rows, dims, True):
                report["errors"].append(f"LL f32 {rows}x{dims} refused")
            got = torch.full((rows, dims), 7.0, device=device)
            if not comm.all_reduce_rows_f32(part, got):
                if wide and small.bulk_chunk_rows(rows, dims, True):
                    report["errors"].append(f"bulk f32 {rows}x{dims} refused")
                continue
            f32_shapes += 1
            if not same(got, oracle32(part)):
                report["errors"].append(f"bulk f32 all-reduce {rows}x{dims}")
    report["f32_shapes"] = f32_shapes
    report["ll32_shapes"] = ll32_shapes

    # Hierarchical all-reduce (cohorts whose halves are fully NVLink-connected and paired): bitwise
    # (ranks 0..h-1 in order) + (ranks h..2h-1 in order) in FP32, rounded once to FP16 or kept FP32.
    half = world // 2

    def oracle_hier(part):
        gathered = torch.empty(world * part.numel(), device=device)
        gather(part, gathered, False)
        gathered = gathered.view(world, *part.shape)
        low, high = gathered[0].clone(), gathered[half].clone()
        for peer in range(1, half):
            low += gathered[peer]
            high += gathered[half + peer]
        return low + high

    hier_shapes = 0
    report["hier"] = small.hier_lines(1, 5120) > 0
    for dims in (5120, 2816):
        for rows in (1, 2, 5, 6, 11, 16, 25, 26):
            part = special(torch.empty(rows, dims, device=device), rows, 3 * dims + rows)
            want32 = oracle_hier(part)
            for dtype in (torch.float16, torch.float32):
                got = torch.full((rows, dims), 7.0, dtype=dtype, device=device)
                if comm.all_reduce_rows_hier(part, got):
                    hier_shapes += 1
                    if not same(got, want32.to(dtype)):
                        report["errors"].append(f"hier {dtype} all-reduce {rows}x{dims}")
                elif small.hier_lines(rows, dims, dtype == torch.float32):
                    report["errors"].append(f"hier {dtype} {rows}x{dims} refused")
    report["hier_shapes"] = hier_shapes
    def pair(rows, dims, salt):
        """FP16 partial pairs (add_halves fused into the hier paths): special's values rounded to FP16, plus FP16
        subnormal columns (exact FP16 -> FP32 conversion) and pairs whose FP32 sum exceeds the FP16 range (no FP16
        rounding before the cross-rank sum)."""
        pa = special(torch.empty(rows, dims, device=device), rows, 2 * salt).half()
        pb = special(torch.empty(rows, dims, device=device), rows, 2 * salt + 1).half()
        pa[:, 5::11] = 2.0 ** -20 * (rank - 3)
        pb[:, 5::11] = 2.0 ** -24 * (rank + 1)
        pa[:, 6::11] = pb[:, 6::11] = 65504.0
        return pa, pb

    # FP16 partial pairs (add_halves fused): the FP32 sums a.float() + b.float() of each rank's rows, the same bits.
    for dims in (5120, 2816):
        for rows in (1, 6, 25):
            pa, pb = pair(rows, dims, 7 * dims + rows)
            for dtype in (torch.float16, torch.float32):
                got = torch.full((rows, dims), 7.0, dtype=dtype, device=device)
                if comm.all_reduce_rows_hier(pa, got, pb):
                    if not same(got, oracle_hier(pa.float() + pb.float()).to(dtype)):
                        report["errors"].append(f"hier pair {dtype} all-reduce {rows}x{dims}")
                elif small.hier_lines(rows, dims, dtype == torch.float32):
                    report["errors"].append(f"hier pair {dtype} {rows}x{dims} refused")
    # 128-byte lines: the hierarchical sums, bitwise, of FP32 partials and FP16 pairs, FP16 and FP32 out.
    hier128_shapes = 0
    for dims in (5120, 2816, 32768):
        for rows in (1, 3, 7, 16, 48, 96, 97):
            part = special(torch.empty(rows, dims, device=device), rows, 11 * dims + rows)
            pa, pb = pair(rows, dims, 17 * dims + rows)
            for dtype in (torch.float16, torch.float32):
                for inputs, partial in (((part,), part), ((pa, pb), pa.float() + pb.float())):
                    got = torch.full((rows, dims), 7.0, dtype=dtype, device=device)
                    if comm.all_reduce_rows_hier128(inputs[0], got, *inputs[1:]):
                        hier128_shapes += 1
                        if not same(got, oracle_hier(partial).to(dtype)):
                            report["errors"].append(f"hier128 {len(inputs)} {dtype} all-reduce {rows}x{dims}")
                    elif small.hier128_units(rows, dims, dtype == torch.float32):
                        report["errors"].append(f"hier128 {dtype} {rows}x{dims} refused")
    report["hier128_shapes"] = hier128_shapes
    # Six weighted FP16 rows and an addend per row: the FP32 sum of the rows with a weight, in order, then the addend.
    # The values of a row without one (NaN here) are not used.
    for rows in (1, 6, 11, 48, 64):
        generator = torch.Generator().manual_seed(1000 * rows + rank)
        weights = torch.rand(rows, 6, generator=generator)
        weights[torch.rand(rows, 6, generator=generator) < 0.5] = 0.
        weights[0] = 0.
        terms = (torch.randn(rows * 6, 5120, generator=generator) * 3).half()
        terms[weights.flatten() == 0] = float("nan")
        weights, terms = weights.to(device), terms.to(device)
        addend = pair(rows, 5120, 23 * 5120 + rows)[1]
        partial = torch.zeros(rows, 5120, device=device)
        for k in range(6):
            partial = torch.where(weights[:, k:k + 1] != 0, partial + terms[k::6].float(), partial)
        got = torch.full((rows, 5120), 7.0, dtype=torch.float16, device=device)
        if comm.all_reduce_rows_hier128(terms, got, addend, weights):
            if not same(got, oracle_hier(partial + addend.float()).half()):
                report["errors"].append(f"hier128 weighted all-reduce {rows}x5120")
        elif small.hier128_units(rows, 5120):
            report["errors"].append(f"hier128 weighted {rows}x5120 refused")
    def oracle_hier16(part, scale=1.0):
        """hier16_kernel's roundings: ``part``, FP32, is this rank's times ``scale``. A quarter of the columns is added up
        by one member of each half: its own part as it is, the others' rounded; then the halves' sums, rounded, and the total."""
        gathered = torch.empty(world * part.numel(), device=device)
        gather(part, gathered, False)
        gathered = gathered.view(world, *part.shape)
        quarter, out = part.shape[1] // half, torch.empty(part.shape, dtype=torch.float16, device=device)
        for member in range(half):
            columns, sums = slice(member * quarter, (member + 1) * quarter), []
            for first in (0, half):
                for peer in range(half):
                    value = gathered[first + peer][:, columns]
                    value = value if peer == member else value.half().float()
                    total = value if peer == 0 else total + value
                sums.append(total.half().float())
            out[:, columns] = ((sums[0] + sums[1]) / scale).half()
        return out

    # FP16 parts that stay FP16 on every hop: a part (into another tensor, in place, scaled) and a pair.
    hier16_shapes = 0
    for dims in (5120, 2816):
        for rows in (1, 7, 81, 129, 320, 321):
            pa, pb = pair(rows, dims, 29 * dims + rows)
            got = torch.full((rows, dims), 7.0, dtype=torch.float16, device=device)
            admitted = small.hier16_units(rows, dims) > 0
            if comm.all_reduce_rows_hier16(pa, got) != admitted:
                report["errors"].append(f"hier16 {rows}x{dims} refused")
            if not admitted:
                continue
            hier16_shapes += 1
            own, scaled = pa.clone(), pa.clone()
            comm.all_reduce_rows_hier16(own, own)
            comm.all_reduce_rows_hier16(scaled, scaled, scale=0.125)
            want = oracle_hier16(pa.float())
            if not (same(got, want) and same(own, want) and same(scaled, oracle_hier16(pa.float(), 0.125))):
                report["errors"].append(f"hier16 all-reduce {rows}x{dims}")
            comm.all_reduce_rows_hier16(pa, got, pb, 0.125)
            if not same(got, oracle_hier16((pa.float() + pb.float()) * 0.125, 0.125)):
                report["errors"].append(f"hier16 pair {rows}x{dims}")
    report["hier16_shapes"] = hier16_shapes
    # A line torn on its way (flag before payload) shows as a difference from the reference's result: new values in every
    # call, 400 replays per shape.
    torn = torch.zeros((), dtype=torch.int64, device=device)

    def count_torn(part, a, b, calls, reference, lines):
        bits = torch.int16 if a.dtype == torch.float16 else torch.int32

        def chaotic():
            for _ in range(calls):
                part.mul_(997.13).add_(0.1 * rank + 0.01).frac_()
                reference(part, a)
                lines(part, b)
                torn.add_((a.view(bits) != b.view(bits)).any())

        with torch.cuda.stream(side):
            chaotic()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            chaotic()
        for _ in range(400):
            graph.replay()
        torch.cuda.synchronize()
        del graph

    for rows in (1, 6, 32) if report["hier"] else ():          # against the 16-byte lines' sums
        a = torch.empty(rows, 5120, dtype=torch.float16, device=device)
        count_torn(torch.rand(rows, 5120, device=device), a, torch.empty_like(a), 32, comm.all_reduce_rows_hier,
                   comm.all_reduce_rows_hier128)
    if int(torn):
        report["errors"].append(f"hier128: {int(torn)} of 38400 graph calls differ from the 16-byte lines")
    torn.zero_()
    for rows in (16, 129) if report["hier"] else ():           # against the gathered parts
        a = torch.empty(rows, 5120, dtype=torch.float16, device=device)
        count_torn(torch.rand(rows, 5120, device=device), a, torch.empty_like(a), 8,
                   lambda part, out: out.copy_(oracle_hier16(part.half().float())),
                   lambda part, out: comm.all_reduce_rows_hier16(part.half(), out))
    if int(torn):
        report["errors"].append(f"hier16: {int(torn)} of 6416 calls differ from the gathered parts")
    torn.zero_()
    for count in (1032, 4096, 65536) if gather128 else ():      # against NCCL's gather
        a = torch.empty(world, count, device=device)
        count_torn(torch.rand(count, device=device), a, torch.empty_like(a), 16,
                   lambda part, out: gather(part, out, False), lambda part, out: gather(part, out, True))
    if int(torn):
        report["errors"].append(f"gather128: {int(torn)} of 19200 graph calls differ from NCCL's")
    part = torch.randn(5, 2560, device=device)
    got = torch.empty(5, 2560, dtype=torch.float16, device=device)
    want, mixed = oracle(part), torch.empty(world * 1001, dtype=torch.float16, device=device)
    filler = torch.empty(1001, dtype=torch.float16, device=device)
    fill(filler, rank, 7)

    wide_part = torch.randn(64, 2560, device=device)
    wide_got = torch.empty(64, 2560, dtype=torch.float16, device=device)
    wide_want = oracle(wide_part)

    f32_part = special(torch.empty(40, 5632, device=device), 40, 1)
    f32_got = torch.empty_like(f32_part)
    f32_want = oracle32(f32_part)
    ll_part = special(torch.empty(6, 5632, device=device), 6, 2)
    ll_got = torch.empty_like(ll_part)
    ll_want = oracle32(ll_part)
    hier_part = special(torch.empty(11, 5120, device=device), 11, 3)
    hier_got = torch.empty(11, 5120, dtype=torch.float16, device=device)
    hier_want = oracle_hier(hier_part).half()
    lines_part = special(torch.empty(48, 5120, device=device), 48, 4)
    lines_got = torch.empty(48, 5120, dtype=torch.float16, device=device)
    lines_want = oracle_hier(lines_part).half()
    parts_got, parts_want = torch.empty_like(lines_got), oracle_hier16(lines_part.half().float())
    lines_half = lines_part.half()

    def reduce_body():
        for _ in range(3):
            comm.all_reduce_rows(part, got)
            comm.all_gather(filler, mixed)
            comm.all_reduce_rows(wide_part, wide_got)  # bulk where P1_SMALL_ALLREDUCE_BYTES admits 64 rows
            comm.all_reduce_rows_ll(ll_part, ll_got)
            comm.all_reduce_rows_hier(hier_part, hier_got)
            comm.all_reduce_rows_hier128(lines_part, lines_got)
            comm.all_reduce_rows_hier16(lines_half, parts_got)        # the same mailbox by turns
            if wide:
                comm.all_reduce_rows_f32(f32_part, f32_got)

    with torch.cuda.stream(side):
        reduce_body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        reduce_body()
    for _ in range(50):
        got.zero_()
        wide_got.zero_()
        f32_got.zero_()
        ll_got.zero_()
        hier_got.zero_()
        lines_got.zero_()
        parts_got.zero_()
        graph.replay()
        if report["hier"]:
            bad += (hier_got.view(torch.int16) != hier_want.view(torch.int16)).any().to(torch.int64)
            bad += (lines_got.view(torch.int16) != lines_want.view(torch.int16)).any().to(torch.int64)
            bad += (parts_got.view(torch.int16) != parts_want.view(torch.int16)).any().to(torch.int64)
        bad += (ll_got.view(torch.int32) != ll_want.view(torch.int32)).any().to(torch.int64)
        bad += (got.view(torch.int16) != want.view(torch.int16)).any().to(torch.int64)
        bad += (wide_got.view(torch.int16) != wide_want.view(torch.int16)).any().to(torch.int64)
        if wide:
            bad += (f32_got.view(torch.int32) != f32_want.view(torch.int32)).any().to(torch.int64)
    torch.cuda.synchronize()
    if int(bad):
        report["errors"].append(f"all-reduce graph: {int(bad)} mismatching replays")
    del graph
    comm.close()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
