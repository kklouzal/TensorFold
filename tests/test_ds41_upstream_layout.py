"""DeepSeek-V4.1 upstream llama.cpp ``deepseek41`` GGUF layout (Flash 1214 GSQ-RCO builds) read as the ISTA layout:
the same Engram constants, table rows, split and gate, from synthetic fixtures of both layouts."""

import os

import numpy as np
import pytest
import torch
from gguf_fixture import write
from providerone.families.deepseek_v4.cuda.weights import (
    ENGRAM_TABLE,
    IQ4_NL,
    Geometry,
    Loader,
    Shards,
    engram_split,
    upstream_engram_constants,
)
from providerone.gguf_file import GGUFCheckpoint

H, COLS, VOCAB = 64, 24, 50
RNG = np.random.default_rng(7)
PRIMES = RNG.integers(2, 9, size=(2, COLS)).astype(np.int64)          # bucket counts per head, per Engram layer
ROWS = tuple(int(r) for r in PRIMES.sum(axis=1))
TOKEN_MAP = RNG.integers(0, 40, size=VOCAB).astype(np.int32)
MULT = (RNG.integers(1, 2**40, size=(2, 4)) * 2 + 1).astype(np.int64)
TABLE = RNG.integers(0, 256, size=sum(ROWS) * 144).astype(np.uint8)


def bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16)


Q = bf16(RNG.standard_normal((4, H)))
K = bf16(RNG.standard_normal((4, H)))
WKV = RNG.standard_normal((32, H)).astype(np.float32)


def widen(h):
    return (h.astype(np.uint32) << 16).view(np.float32)


def u8(a):
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), np.uint8)


def ista(tmp_path):
    local = np.concatenate([np.zeros((2, 1), np.int64), np.cumsum(PRIMES, axis=1)[:, :-1]], axis=1)
    backbone = write(tmp_path / "ista.gguf", [
        ("engram_token_map.weight", (VOCAB,), 26, u8(TOKEN_MAP)),
        ("engram_primes.weight", (2, COLS), 27, u8(PRIMES)),
        ("engram_offsets.weight", (2, COLS), 27, u8(local)),
        ("engram_multipliers.weight", (2, 4), 27, u8(MULT)),
        ("blk.1.engram_q.weight", (4, H), 30, u8(Q)),
        ("blk.1.engram_k.weight", (4, H), 30, u8(K)),
        ("blk.1.engram_wkv.weight", (32, H), 0, u8(WKV)),
    ], {"general.architecture": "deepseek41"})
    engram = write(tmp_path / "engram.gguf", [(ENGRAM_TABLE, (sum(ROWS), 256), IQ4_NL, TABLE)], {})
    return backbone, engram


def upstream(tmp_path, name="up", table_type=IQ4_NL):
    flat = PRIMES.reshape(-1)
    meta = {"general.architecture": "deepseek41", "deepseek41.ple.layers": [1, 14], "deepseek41.ple.ngram_size": 4,
            "deepseek41.ple.heads_per_ngram": 8, "deepseek41.ple.head_vocab_sizes": [int(v) for v in flat],
            "deepseek41.ple.head_offsets": [int(v) for v in np.concatenate(([0], np.cumsum(flat)[:-1]))],
            "deepseek41.ple.layer_multipliers": [int(v) for v in MULT.reshape(-1)],
            "deepseek41.engram.token_map": [int(v) for v in TOKEN_MAP]}
    gate = widen(Q) * widen(K)
    # as the 1214 builds ship: the first shard holds the metadata and no tensors, the others split keys only
    head, first, second = (tmp_path / f"{name}-0000{i}-of-00003.gguf" for i in (1, 2, 3))
    split = {"split.count": 3, "split.tensors.count": 3}
    write(head, [], {**meta, **split, "split.no": 0})
    write(first, [("blk.1.engram_gate.weight", (4, H), 0, u8(gate)),
                  ("blk.1.engram_kv.weight", (32, H), 0, u8(WKV))], {**split, "split.no": 1})
    # Q4_K rows have IQ4_NL's 144 bytes per 256 values: the same bytes, refused by type
    write(second, [(ENGRAM_TABLE, (sum(ROWS), 256), table_type, TABLE)], {**split, "split.no": 2})
    return head, second


def test_upstream_constants_table_and_split_match_ista(tmp_path):
    backbone, engram = ista(tmp_path)
    first, second = upstream(tmp_path)
    geometry = Geometry(engram_rows=ROWS)
    a, b = Shards(backbone, engram), Shards(first, second)
    try:
        assert not a.upstream and b.upstream
        la, lb = (Loader(s, 0, "cpu", None) for s in (a, b))
        for name, dtype in (("engram_token_map.weight", torch.int32), ("engram_primes.weight", torch.int64),
                            ("engram_offsets.weight", torch.int64), ("engram_multipliers.weight", torch.int64)):
            x, y = la.integers(name), lb.integers(name)
            assert x.dtype == y.dtype == dtype and x.shape == y.shape and torch.equal(x, y), name
        assert engram_split(a, geometry) == engram_split(b, geometry) == ROWS
        ta, tb = a.engram, b.engram
        assert (ta.rows, ta.row_bytes, ta.ggml_type) == (tb.rows, tb.row_bytes, tb.ggml_type)
        assert bytes(np.memmap(ta.path, np.uint8, "r")[ta.offset:ta.offset + ta.nbytes]) == \
            bytes(np.memmap(tb.path, np.uint8, "r")[tb.offset:tb.offset + tb.nbytes])
        assert tb.path == second.resolve()
        # the gate kernel's FP32 q * k: ISTA BF16 pair vs upstream (gate, ones) is the same value bit for bit
        q, k = la.floating("blk.1.engram_q.weight", torch.float32), la.floating("blk.1.engram_k.weight", torch.float32)
        gate = lb.floating("blk.1.engram_gate.weight", torch.float32)
        assert torch.equal((q * k).view(torch.int32), (gate * torch.ones_like(gate)).view(torch.int32))
        assert torch.equal(la.dense("blk.1.engram_wkv.weight", dtype=torch.float32),
                           lb.dense("blk.1.engram_kv.weight", dtype=torch.float32))
        assert [p for p, *_ in b.placement_files()] == [str(p.resolve()) for p in sorted(tmp_path.glob("up-*.gguf"))]
    finally:
        a.close()
        b.close()


def test_upstream_bound_identity_and_engram_file_rules(tmp_path):
    first, second = upstream(tmp_path)
    unbound = Shards(first, first)              # config engram_file may name any shard of the backbone
    bound = Shards(first, second, bind_files=True)
    try:
        assert bound.placement_files() == unbound.placement_files()
        fd = bound.duplicate_file(bound.engram.path)       # the Engram mapping's descriptor (startup.map_engram)
        try:
            assert os.pread(fd, 144, bound.engram.offset) == TABLE[:144].tobytes()
        finally:
            os.close(fd)
    finally:
        unbound.close()
        bound.close()
    _, engram = ista(tmp_path)
    with pytest.raises(ValueError, match="engram_file must name one of its own shards"):
        Shards(first, engram)
    other, _ = upstream(tmp_path, "q4k", table_type=12)
    with pytest.raises(ValueError, match="must be IQ4_NL"):
        Shards(other, other)


def test_upstream_metadata_is_checked(tmp_path):
    first, _ = upstream(tmp_path)
    meta = dict(GGUFCheckpoint.open(first).metadata)
    good = upstream_engram_constants(meta)
    assert good["engram_offsets.weight"][:, 0].tolist() == [0, 0]
    bad = dict(meta, **{"deepseek41.ple.head_offsets": [0] * (2 * COLS)})
    with pytest.raises(ValueError, match="running sums"):
        upstream_engram_constants(bad)
    bad = dict(meta, **{"deepseek41.ple.layer_multipliers": [2] * 8})
    with pytest.raises(ValueError, match="odd and positive"):
        upstream_engram_constants(bad)
    bad = {k: v for k, v in meta.items() if k != "deepseek41.engram.token_map"}
    with pytest.raises(ValueError, match="Engram metadata"):
        upstream_engram_constants(bad)
