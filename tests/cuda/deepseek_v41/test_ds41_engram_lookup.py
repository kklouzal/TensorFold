"""The native Engram row lookup (sm70/ds41_engram.cu) out of pinned host memory: bitwise llama.cpp's
dequantize_block_iq4_nl, zeros for ids outside the table, tables that start inside a mapping, graph replay; and the same
rows when eight GPUs share the reading (``HostEngram.lookup`` with a communicator), eager and in graphs.

Script mode, ``python test_ds41_engram_lookup.py OUT.json CONFIG``: times both on a model's own table (CONFIG: the model's
config.json), registered as serving registers it, all eight GPUs at the same time: us a call, in graphs up to 64 rows."""

import json
import os
import socket
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")
LEVELS = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
HEADS, ROW_BYTES = 24, 144


def table(rows, seed=0):
    """Random codes under finite FP16 scales of every sign and magnitude, in pinned host memory."""
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (rows, 8, 18), generator=g, dtype=torch.uint8)
    scale = torch.randn(rows, 8, generator=g) * torch.tensor(10.0) ** (torch.rand(rows, 8, generator=g) * 9 - 7)
    scale[0] = 0.0
    blocks[:, :, :2] = scale.clamp(-500, 500).half()[..., None].contiguous().view(torch.uint8)
    return blocks.view(rows, ROW_BYTES).pin_memory()


def reference(raw, ids):
    """FP16 [T, 24 * 256] by the definition, FP32 on the CPU."""
    known = (ids >= 0) & (ids < raw.shape[0])
    blocks = raw[torch.where(known, ids, 0)].view(*ids.shape, 8, 18)
    scale = blocks[..., :2].contiguous().view(torch.float16).float()
    codes = blocks[..., 2:].long()
    values = torch.tensor(LEVELS, dtype=torch.float32)[torch.cat((codes & 15, codes >> 4), -1)] * scale
    return torch.where(known[..., None, None], values, 0.0).half().reshape(ids.shape[0], -1)


def ids_of(tokens, rows, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, rows, (tokens, HEADS), generator=g)
    ids[0, :4] = torch.tensor([0, rows - 1, -1, rows])
    ids[-1, -2:] = torch.tensor([-(1 << 40), 1 << 40])
    return ids


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("tokens", [1, 2, 6, 48, 427, 3000])
@pytest.mark.parametrize("first", [0, 5])       # rows before the table's own in the same mapping
def test_rows_are_the_decoder_bits(tokens, first):
    from providerone.cuda.sm70.ds41_engram import lookup

    raw, rows = table(4096), 4096 - first
    ids = ids_of(tokens, rows, tokens)
    hashes = torch.stack((ids, ids.flip(0)), 1).cuda()      # [T, 2, 24], as the hash state gives them
    out = torch.full((tokens + 1, HEADS * 256), 7.0, dtype=torch.float16, device="cuda")
    for channel, want in ((0, ids), (1, ids.flip(0))):
        lookup(hashes[:, channel], raw.data_ptr() + first * ROW_BYTES, rows, out[:tokens])
        assert same(out[:tokens].cpu(), reference(raw[first:], want))
        assert bool((out[tokens] == 7.0).all())


def test_replays_with_new_ids():
    from providerone.cuda.sm70.ds41_engram import lookup, prepare

    prepare()
    raw = table(512)
    ids, out = torch.zeros(6, HEADS, dtype=torch.int64, device="cuda"), torch.empty(6, 6144, dtype=torch.float16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lookup(ids, raw.data_ptr(), 512, out)
    for seed in range(3):
        want = ids_of(6, 512, seed)
        ids.copy_(want)
        graph.replay()
        assert same(out.cpu(), reference(raw, want))


def test_fetched_rows_decode_to_the_lookup():
    from providerone.cuda.sm70.ds41_engram import decode, fetch

    raw = table(4096)
    for tokens in (1, 6, 333):
        ids = ids_of(tokens, 4096, tokens)
        placed = ids.cuda()
        rows = torch.full((tokens + 1, HEADS, ROW_BYTES), 9, dtype=torch.uint8, device="cuda")
        fetch(placed, raw.data_ptr(), 4096, rows[:tokens])
        known = (ids >= 0) & (ids < 4096)
        assert torch.equal(rows[:tokens].cpu(), torch.where(known[..., None], raw[torch.where(known, ids, 0)], 0).byte())
        assert bool((rows[tokens] == 9).all())
        out = torch.empty(tokens, 6144, dtype=torch.float16, device="cuda")
        rows[:tokens][~known.cuda()] = 77                    # what an unknown id's bytes are does not matter
        assert same(decode(placed, rows[:tokens], 4096, out).cpu(), reference(raw, ids))


def test_refuses_what_it_cannot_read():
    from providerone.cuda.sm70.ds41_engram import decode, fetch, lookup

    raw = table(16)
    ids, out = torch.zeros(2, HEADS, dtype=torch.int64, device="cuda"), torch.empty(2, 6144, dtype=torch.float16, device="cuda")
    for bad in ((ids.int(), raw.data_ptr(), 16, out), (ids, raw.data_ptr() + 8, 16, out), (ids, raw.data_ptr(), 0, out),
                (ids, raw.data_ptr(), 16, out.float()), (ids, raw.data_ptr(), 16, out[:1]), (ids.cpu(), raw.data_ptr(), 16, out)):
        with pytest.raises(RuntimeError):
            lookup(*bad)
    rows = torch.zeros(2, HEADS, ROW_BYTES, dtype=torch.uint8, device="cuda")
    for bad in (rows[:1], rows.cpu(), rows[..., :128], rows.char()):
        with pytest.raises(RuntimeError):
            fetch(ids, raw.data_ptr(), 16, bad)
        with pytest.raises(RuntimeError):
            decode(ids, bad, 16, out)


def run_ranks(*mode, world=8):
    """The reports of ``world`` processes of this file, one a GPU."""
    from providerone.cuda import small_gather

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(world)]
    environment = {**os.environ, small_gather.ENV: str(small_gather.MAX_CAPACITY)}
    ranks = [subprocess.Popen([sys.executable, __file__, "rank", str(r), str(world), str(port), *mode],
                              env={**environment, "CUDA_VISIBLE_DEVICES": devices[r]}, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for r in range(world)]
    reports = []
    try:
        for r, rank in enumerate(ranks):
            out, err = rank.communicate(timeout=600)
            assert rank.returncode == 0, f"rank {r}: {err[-4000:]}"
            reports.append(json.loads(out.strip().splitlines()[-1]))
    finally:
        for rank in ranks:
            rank.kill()
    return reports


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="8 GPUs")
def test_shared_reads_give_every_rank_the_same_rows():
    assert [r["wrong"] for r in run_ranks("check")] == [[]] * 8


def check(comm):
    from providerone.families.deepseek_v4.cuda import engram

    host = object.__new__(engram.HostEngram)
    raw, sizes = table(4096), (3000, 1096)
    host.rows, host.address, wrong = sizes, raw.data_ptr(), []
    storage = torch.empty(engram.shared_bytes(3001, 8), dtype=torch.uint8, device="cuda")
    for tokens in (1, 7, 8, 9, 24, 32, 63, 64, 600, 700, 3001):         # both sides of the mailbox's 256 KiB a rank
        ids = torch.stack([ids_of(tokens, n, tokens + n) for n in sizes], 1)
        hashes, out = ids.cuda(), torch.empty(tokens, 6144, dtype=torch.float16, device="cuda")
        for channel, rows in enumerate((raw[:3000], raw[3000:])):
            want = reference(rows, ids[:, channel])
            for place in (None, storage):
                out.fill_(7.0)
                if not same(host.lookup(hashes, channel, out, comm, place).cpu(), want):
                    wrong.append([tokens, channel, place is not None])
    ids, out = torch.zeros(28, 2, HEADS, dtype=torch.int64, device="cuda"), torch.empty(28, 6144, dtype=torch.float16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        host.lookup(ids, 1, out, comm)
    for seed in range(20):
        want = ids_of(28, 1096, seed)
        ids[:, 1].copy_(want)
        graph.replay()
        if not same(out.cpu(), reference(raw[3000:], want)):
            wrong.append(["graph", seed])
    return {"wrong": wrong}


def bench(comm, config):
    """us a call of table 1, every rank reading all rows and sharing them, with new random rows in every call: up to 64 rows
    16 calls in a graph, above 4 calls eager."""
    from providerone.families.deepseek_v4.cuda import engram
    from providerone.families.deepseek_v4.cuda.weights import Shards

    lane = json.loads(Path(config).read_text())
    shards = Shards(*(Path(config).parent / lane[k] for k in ("gguf_file", "engram_file")))
    rows = tuple(int(x) for x in shards.constant("engram_primes.weight").sum(axis=1))
    host = engram.HostEngram(shards.engram.path, shards.engram.offset, rows, comm.rank, comm.store)
    storage = torch.empty(engram.shared_bytes(8192, 8), dtype=torch.uint8, device="cuda")
    generator, found = torch.Generator().manual_seed(1), {}
    for tokens in (6, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 128, 384, 1024, 2048, 8192):
        graphs, calls = tokens <= 64, 16 if tokens <= 64 else 4
        hashes = torch.zeros(calls, tokens, 2, HEADS, dtype=torch.int64, device="cuda")
        out = torch.empty(tokens, 6144, dtype=torch.float16, device="cuda")
        forms = {"all": lambda c: host.lookup(hashes[c], 1, out),
                 "shared": lambda c: host.lookup(hashes[c], 1, out, comm, None if graphs else storage)}
        run = {}
        for name, form in forms.items():
            def body(form=form):
                for c in range(calls):
                    form(c)
            body()
            run[name] = body
            if graphs:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    body()
                run[name] = graph.replay
        times = {name: [] for name in forms}
        for repeat in range(9):
            for name in (("all", "shared"), ("shared", "all"))[repeat % 2]:
                hashes[:, :, 1].copy_(torch.randint(0, rows[1], (calls, tokens, HEADS), generator=generator))
                ready = torch.zeros(8, 1, device="cuda")
                comm.all_gather(ready[comm.rank], ready)
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                run[name]()
                b.record()
                b.synchronize()
                times[name].append(a.elapsed_time(b) * 1e3 / calls)
        found[tokens] = {name: round(statistics.median(v), 1) for name, v in times.items()}
    host.close()
    return {"us": found}


def rank_main(rank, world, port, mode, *more):
    from providerone.cuda.comm import NCCL

    comm = NCCL()
    comm.open(rank, world, "127.0.0.1", port, row_reduce=True)
    report = {"check": check, "bench": bench}[mode](comm, *more)
    torch.cuda.synchronize()
    comm.close()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "rank":
        rank_main(*map(int, sys.argv[2:5]), *sys.argv[5:])
    else:
        reports = run_ranks("bench", sys.argv[2])
        for tokens in reports[0]["us"]:
            worst = {name: max(r["us"][tokens][name] for r in reports) for name in ("all", "shared")}
            print(f"{tokens:>5s} rows: all {worst['all']:8.1f} us, shared {worst['shared']:8.1f} us", flush=True)
        Path(sys.argv[1]).write_text(json.dumps(reports, indent=1))
