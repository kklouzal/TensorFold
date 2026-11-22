"""CPU checks of the DeepSeek-V4.1 DSpark head loader pieces (decode tables, layout, index reader, verification)."""

import json
import math
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorfold.cuda.sm70 import mxfp4_ds41 as mx
from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw


def e4m3fn(code):
    sign = -1.0 if code & 0x80 else 1.0
    e, m = (code >> 3) & 15, code & 7
    return sign * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


def test_fp8_block_decode_every_code_and_scale():
    valid = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    codes = np.resize(valid, (32, 64))                           # every finite code, in two 32x32 blocks
    scales = np.array([[0, 140]], dtype=np.uint8)
    got = dw.fp8_block_decode(codes, scales)
    for (r, c), code in np.ndenumerate(codes):
        assert float(got[r, c]) == e4m3fn(int(code)) * 2.0 ** (int(scales[r // 32, c // 32]) - 127)
    with pytest.raises(ValueError):
        dw.fp8_block_decode(np.full((32, 32), 0x7F, dtype=np.uint8), np.zeros((1, 1), dtype=np.uint8))


def test_audit_counts_fp16_effects():
    exact = torch.tensor([1.0, 2.0 ** -20, 2.0 ** -26, 70000.0, 1 + 2.0 ** -12, 0.0])
    _, a = dw.audit_fp16("t", "F32", exact)
    assert (a.overflow, a.flushed, a.subnormal, a.nonzero) == (1, 1, 1, 5)
    assert a.inexact == 3          # overflow, flush and the 1 + 2^-12 rounding


def test_mxfp4_decode_table():
    codes = torch.arange(256, dtype=torch.uint8).view(1, 16, 16).reshape(16, 16)
    scales = torch.full((16, 1), 127 - 3, dtype=torch.uint8)
    got = mx.decode(codes, scales, torch.float64)
    for r in range(16):
        for j in range(16):
            b = int(codes[r, j])
            assert got[r, 2 * j] == mx.E2M1[b & 15] / 8 and got[r, 2 * j + 1] == mx.E2M1[b >> 4] / 8


def test_layout_partitions_every_rank():
    seen_experts = {}
    for rank in range(8):
        lay = dw.Layout(rank, 8, 4)
        assert lay.heads == 8 and len(lay.experts) == 64 and len(lay.expert_rows) == 576
        for e in lay.experts:
            seen_experts.setdefault(e, set()).add((lay.expert_rows.start, lay.expert_rows.stop))
    assert sorted(seen_experts) == list(range(128))
    assert all(len(v) == 4 and sorted(v)[0][0] == 0 and sorted(v)[-1][1] == 2304 for v in seen_experts.values())
    one = dw.Layout()
    assert one.heads == 64 and len(one.experts) == 128 and len(one.expert_rows) == 2304
    with pytest.raises(ValueError):
        dw.Layout(0, 8, 1)


def test_checkpoint_reader_index(tmp_path):
    tensors = {"mtp.0.a": np.arange(6, dtype=np.float32).reshape(2, 3), "mtp.0.b": np.array([1, 2, 3], dtype=np.uint8)}
    header, blobs, offset = {}, [], 0
    for name, arr in tensors.items():
        raw = arr.tobytes()
        header[name] = {"dtype": "F32" if arr.dtype == np.float32 else "U8", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    body = json.dumps(header).encode()
    (tmp_path / "x.safetensors").write_bytes(struct.pack("<Q", len(body)) + body + b"".join(blobs))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"mtp.0.a": "x.safetensors", "mtp.0.b": "x.safetensors", "embed": "missing.safetensors"}}))
    ck = dw.Checkpoint(tmp_path)
    assert np.array_equal(ck.array("mtp.0.a"), tensors["mtp.0.a"]) and ck.shape("mtp.0.b") == (3,)
    assert math.prod(ck.shape("mtp.0.a")) == 6


def test_greedy_accept():
    from tensorfold.families.deepseek_v4.cuda.dspark_head import greedy_accept
    drafts = torch.tensor([[1, 2, 3, 4, 5], [1, 9, 3, 4, 5], [7, 2, 3, 4, 5]])
    target = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]])
    assert greedy_accept(drafts, target).tolist() == [5, 1, 0]


@pytest.mark.parametrize("captured", [False, True])
def test_padded_dspark_context_rows_write_disjoint_ring_destinations(captured):
    from tensorfold.families.deepseek_v4.cuda.dspark_head import DSparkHead, RING

    if captured and not torch.cuda.is_available():
        pytest.skip("CUDA graph required")
    device = "cuda" if captured else "cpu"
    verify_rows, count, scratch = 6, 32, 2
    n = verify_rows * count
    indices = torch.arange(n, device=device)
    slots = torch.full((n,), scratch, dtype=torch.int64, device=device)
    positions = indices % verify_rows
    taps = torch.empty(n, 0, device=device)
    values = indices[:, None].repeat(1, 512).to(torch.float16)
    head = object.__new__(DSparkHead)
    head.ring = torch.empty(3, 3, RING, 512, device=device, dtype=torch.float16)
    head.combine = lambda rows: rows

    def context(_, positions_for_rotation):
        assert positions_for_rotation is positions
        return values, values + 256, values + 512

    head.context_kv = context

    def forward():
        head.insert_context(slots, taps, positions, padding=(scratch, indices))

    if captured:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            forward()
        side.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            forward()
        run = graph.replay
    else:
        run = forward
    # Different live graph lanes must use their real modulo positions on replay.
    for first in (0, verify_rows * 3):
        slots.fill_(scratch)
        slots[first:first + verify_rows].fill_(1)
        positions[first:first + verify_rows] = indices[:verify_rows] + RING - 2
        head.ring.fill_(-1)
        run()
        expected = torch.full_like(head.ring, -1)
        live = range(first, first + verify_rows)
        padding = [i for i in range(n) if i not in live]
        for stage, rows in enumerate(context(None, positions)):
            expected[scratch, stage, padding] = rows[padding]
            expected[1, stage, (indices[:verify_rows] + RING - 2) % RING] = rows[first:first + verify_rows]
        assert torch.equal(head.ring.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("case", ["mismatch", "limit", "eos", "reachable_failure", "all_match"])
def test_only_reachable_dspark_verify_rows_can_fail(monkeypatch, sampled, case):
    from tensorfold.families.deepseek_v4.cuda import round_sampling
    from tensorfold.families.deepseek_v4.cuda.engine import Decoder

    error = ValueError("bad speculative logits")
    choices = {
        "mismatch": [50, error, error], "limit": [10, error, error],
        "eos": [10, error, error], "reachable_failure": [10, error, 30],
        "all_match": [10, 20, 30],
    }[case]
    expected = {
        "mismatch": [50], "limit": [10], "eos": [10], "reachable_failure": None, "all_match": [10, 20, 30]
    }[case]
    work = []
    stream = SimpleNamespace(sid=7, done=False, out=[9], forced=None, drafts=True,
                             count=2 if case == "limit" else 6, stop_eos=case == "eos",
                             probabilities=None, constraint=None, history=None, counted=work.append)
    decoder = object.__new__(Decoder)
    decoder.streams = {7: stream}
    decoder.eos = (10,)
    decoder.done = SimpleNamespace(synchronize=lambda: None)
    decoder.started = SimpleNamespace(elapsed_time=lambda _: 1)
    decoder.draft_rounds = SimpleNamespace(add=lambda *args: None)
    decoder.spec_rounds, decoder.spec_stats, decoder.bucket = 0, {}, 1
    sampled_rows = SimpleNamespace(choose=lambda: dict(enumerate(choices))) if sampled else None
    compact = [(None, t) if isinstance(t, Exception) else (t, None) for t in choices]
    monkeypatch.setattr(round_sampling, "greedy_tokens", lambda *args: compact)
    decoder.inflight = ([stream], [(0, 42, 9, -1)], 2, None, torch.tensor([[10, 20]]),
                        [0] if sampled else [], sampled_rows, 0)
    assert decoder._collect_spec() == [(stream, expected)]
    if expected is None:
        assert stream.done and stream.error is error and not work
    else:
        assert not stream.done and stream.spec_commit and work == [3]
        assert decoder.spec_stats[1, 2] == [1, len(expected)]


@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("counts", [(-1, -1), (2, -1)])
def test_draft_to_serial_commits_only_with_pending_drafts(captured, counts):
    from tensorfold.families.deepseek_v4.cuda.dspark import SpecShape

    shape = object.__new__(SpecShape)
    shape.count, shape.depth, shape.scratch = 3, 0, 9
    shape.e = SimpleNamespace(geometry=SimpleNamespace(bos=1))
    shape.host = np.zeros((4, shape.count), dtype=np.int64)
    shape.staged = torch.empty((4, shape.count), dtype=torch.int64)
    shape.req_slot = torch.zeros(shape.count, dtype=torch.int32)
    calls = []

    def commit(slots, counts):
        calls.append((slots.tolist(), counts.tolist()))

    def forward():
        calls.append("forward")
        return "result"

    shape.d = SimpleNamespace(spec=SimpleNamespace(commit=commit))
    shape.out = "result"
    shape.graph = SimpleNamespace(replay=forward) if captured else None
    shape.body = forward
    assert shape.run([(4, 17, 30, counts[0]), (5, 21, 35, counts[1])]) == "result"
    expected = [([4, 5], [2, -1])] if counts[0] >= 0 else []
    assert calls == expected + ["forward"]
