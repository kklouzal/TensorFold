"""The native Engram row lookup (sm70/ds41_engram.cu) out of pinned host memory: bitwise llama.cpp's
dequantize_block_iq4_nl, zeros for ids outside the table, tables that start inside a mapping, graph replay.

Script mode, ``python test_ds41_engram_lookup.py OUT.json [CONFIG]``: times it on a model's own table (CONFIG: the model's
config.json), registered as serving registers it, with every visible GPU reading at the same time, against the former
Triton lookup."""

import json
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
    from tensorfold.cuda.sm70.ds41_engram import lookup

    raw, rows = table(4096), 4096 - first
    ids = ids_of(tokens, rows, tokens)
    hashes = torch.stack((ids, ids.flip(0)), 1).cuda()      # [T, 2, 24], as the hash state gives them
    out = torch.full((tokens + 1, HEADS * 256), 7.0, dtype=torch.float16, device="cuda")
    for channel, want in ((0, ids), (1, ids.flip(0))):
        lookup(hashes[:, channel], raw.data_ptr() + first * ROW_BYTES, rows, out[:tokens])
        assert same(out[:tokens].cpu(), reference(raw[first:], want))
        assert bool((out[tokens] == 7.0).all())


def test_replays_with_new_ids():
    from tensorfold.cuda.sm70.ds41_engram import lookup, prepare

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


def test_refuses_what_it_cannot_read():
    from tensorfold.cuda.sm70.ds41_engram import lookup

    raw = table(16)
    ids, out = torch.zeros(2, HEADS, dtype=torch.int64, device="cuda"), torch.empty(2, 6144, dtype=torch.float16, device="cuda")
    for bad in ((ids.int(), raw.data_ptr(), 16, out), (ids, raw.data_ptr() + 8, 16, out), (ids, raw.data_ptr(), 0, out),
                (ids, raw.data_ptr(), 16, out.float()), (ids, raw.data_ptr(), 16, out[:1]), (ids.cpu(), raw.data_ptr(), 16, out)):
        with pytest.raises(RuntimeError):
            lookup(*bad)


def main(out, config="/home/kklouzal/models/ds41-1214-tf/config.json"):
    from tensorfold.cuda.sm70 import ds41_engram
    from tensorfold.families.deepseek_v4.cuda import engram
    from tensorfold.families.deepseek_v4.cuda.weights import Shards

    lane = json.loads(Path(config).read_text())
    shards = Shards(*(Path(config).parent / lane[k] for k in ("gguf_file", "engram_file")))
    rows = tuple(int(x) for x in shards.constant("engram_primes.weight").sum(axis=1))
    host = engram.HostEngram(shards.engram.path, shards.engram.offset, rows, 0, torch.distributed.HashStore())
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    ds41_engram.prepare()

    def native(hashes, to):
        ds41_engram.lookup(hashes[:, 1], host.address + rows[0] * ROW_BYTES, rows[1], to)

    def triton(hashes, to):
        engram._gather_iq4nl[(hashes.shape[0] * HEADS,)](hashes, host.pointer, to, 1, rows[0], rows[1], HEADS=HEADS)

    result, generator = {}, torch.Generator().manual_seed(1)
    for tokens in (1, 6, 16, 32, 48, 256, 2048, 8192):
        calls, repeats = (16, 7) if tokens <= 256 else (2, 5)
        for readers in ([devices[:1], devices] if len(devices) > 1 else [devices]):
            times = {"native": [], "triton": []}
            outs = [torch.empty(tokens, HEADS * 256, dtype=torch.float16, device=d) for d in readers]
            for repeat in range(repeats + 1):       # the first warms the kernels
                for name, call in (("native", native), ("triton", triton))[::1 if repeat % 2 else -1]:
                    # new random rows every call, the same on every GPU, as the ranks read them
                    ids = torch.stack([torch.randint(0, r, (calls, tokens, HEADS), generator=generator) for r in rows], 2)
                    placed, marks = [ids.to(d) for d in readers], []
                    for d, on_device, to in zip(readers, placed, outs):
                        with torch.cuda.device(d):
                            torch.cuda.synchronize()
                            torch.cuda._sleep(20_000_000)   # every GPU's calls are queued before the first starts
                            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            a.record()
                            for c in range(calls):
                                call(on_device[c], to)
                            b.record()
                            marks.append((a, b))
                    for d in readers:
                        torch.cuda.synchronize(d)
                    if repeat:
                        times[name].append(max(a.elapsed_time(b) for a, b in marks) * 1e3 / calls)
            with torch.cuda.device(readers[-1]):
                other = torch.empty_like(outs[-1])
                native(placed[-1][-1], outs[-1])
                triton(placed[-1][-1], other)
                assert same(outs[-1], other), "the two lookups differ"
            medians = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
            result[f"{tokens} tokens, {len(readers)} GPUs"] = medians
            print(f"{tokens:5d} tokens, {len(readers)} GPUs: " + ", ".join(f"{k} {v:8.1f} us" for k, v in medians.items()), flush=True)
    Path(out).write_text(json.dumps(result, indent=1))
    host.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
