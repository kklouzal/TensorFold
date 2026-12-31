"""Gemma4 RotorQuant full-attention kernels (rotor_attention.py) on the GPU.

References: the BF16 path's own kernels supply the exact K/V operands and RoPE'd queries; the Torch reference
(tests/gemma_rotorquant_reference.py, on the pinned rotorquant_ref codec) encodes, decodes and attends in float64.
Contracts: encoded codes within the codec's FP32 index envelope of the reference (exact where it is a singleton),
decoded tiles bit-identical to dequant_ref, attention within BF16 kernel rounding of the float64 L1 reference and
within the derived quantization bound of the BF16 oracle; every forward split, sequential/parallel launch,
prepared-prompt path, rollback, snapshot restore and graph replay bit-identical.
"""

from __future__ import annotations

import random

import gemma_rotorquant_reference as ref
import pytest
import torch
from test_gemma_cuda_target import target

from providerone.families.gemma4.cuda import attention, rotor_attention
from providerone.families.gemma4.cuda.graphs import Graphs
from providerone.families.gemma4.cuda.state import ROTOR_PREPARED, State
from providerone.families.gemma4.cuda.weights import Config
from providerone.families.qwen4_exp.cuda import rotorquant_ref as rq

DEV = torch.device("cuda")
EPS = 1e-6
FORMATS = ("rotorquant8-norm", "rotorquant-iso64-norm4")


def config():
    return Config(hidden=2816, layers=1, vocab=262144, heads=16, kv_heads=8, global_kv_heads=2,
                  head_dim=256, global_head_dim=512, intermediate=2112, moe_width=704, experts=128, top_k=8,
                  window=1024, max_position=262144, eps=EPS, softcap=30.0, layer_types=("full_attention",),
                  rope_theta=1e4, global_rope_theta=1e6, global_rotary_fraction=0.25, vision_bidirectional=True)


def inverse():
    inv = torch.pow(1e6, -torch.arange(0, 512, 2, dtype=torch.float32, device=DEV) / 512)
    inv[64:] = 0
    return inv


class Stream:
    """Random raw full-attention projections for positions 0..T-1, a fixed function of position."""

    def __init__(self, total, seed=0, scale=3.0):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def rnd(*shape):
            return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).to(DEV)

        self.q, self.k = rnd(total, 16 * 512), rnd(total, 2 * 512)
        self.qw, self.kw = rnd(512) * 0.1 + 1, rnd(512) * 0.1 + 1


def run(name, s, splits, *, sequential=None, mlx=False, state=None, scratch=None):
    """Production RotorQuant kernels over the given forward sizes -> (outputs, folded queries, state)."""
    st = state or State(config(), DEV, 4096, rows=max(max(splits), 16), kv_format=name)
    rotor = rotor_attention.Rotor(name, DEV)
    inv = inverse()
    outs, queries = [], []
    for rows in splits:
        p = st.position
        st.check(rows)
        st.pos.fill_(p)
        q = rotor_attention.prep(s.q[p:p + rows], s.k[p:p + rows], s.qw, s.kw, inv, st.pos, st.raw[0], st.inv[0],
                                 rotor, eps=EPS, round_normalized=mlx)
        chunks = (p + rows - 1) // attention.GLOBAL_CHUNK + 1
        if scratch is not None:
            out = rotor_attention.full_prepared(q, st.raw[0], st.inv[0], st.pos, rotor, chunks=chunks,
                                                length=p + rows, scratch=scratch)
        else:
            out = rotor_attention.full(q, st.raw[0], st.inv[0], st.pos, rotor, chunks=chunks, sequential=sequential)
        outs.append(out)
        queries.append(q)
        st.advance(rows)
    return torch.cat(outs), torch.cat(queries), st


def bf16_operands(s, total, mlx=False):
    """The BF16 path's RoPE'd queries and exact K/V operands for positions [0, total) (attention.py kernels)."""
    c = config()
    st = State(c, DEV, 4096, rows=1024)
    scratch = (torch.empty((4096, 2, 512), dtype=torch.bfloat16, device=DEV),
               torch.empty((4096, 2, 512), dtype=torch.bfloat16, device=DEV))
    inv = inverse()
    queries = []
    for p in range(0, total, 1024):
        rows = min(1024, total - p)
        st.pos.fill_(p)
        q = attention.prep_full(s.q[p:p + rows], s.k[p:p + rows], s.qw, inv, st.pos, st.raw[0], st.inv[0], eps=EPS,
                                round_normalized=mlx)
        attention.full_prepared(q, st.raw[0], st.inv[0], s.kw, inv, st.pos, chunks=(p + rows - 1) // 512 + 1,
                                length=p + rows, round_normalized=mlx, scratch=scratch)
        queries.append(q)
        st.advance(rows)
    return torch.cat(queries), scratch[0][:total].clone(), scratch[1][:total].clone()


def ulps(a, b):
    return (a.view(torch.int16).int() - b.view(torch.int16).int()).abs().max().item()


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("mlx", [False, True])
def test_encoder_codes_scales_and_folded_queries_match_the_reference(name, mlx):
    total = 200
    s = Stream(total, seed=11)
    _, folded, st = run(name, s, [100, 1, 99], mlx=mlx)
    q, keys, values = bf16_operands(s, total, mlx)
    bits, variant = ref.codec(name)
    groups = ref.sources(keys, values).cpu()
    expected_codes, expected_scales = ref.encode(groups, name)
    codes, scales = st.raw[0][:total].cpu(), st.inv[0][:total].cpu()
    # Index-envelope parity (tests/cuda/test_flashnext_rotorquant.py): exact wherever every legal FP32 sum tree lies in
    # one centroid bin; at a certified two-bin threshold ambiguity the kernel and the reference may differ by one bin.
    width = 128 * bits // 8
    for source, packed, scale, want, want_scale in zip(groups.reshape(-1, 128), codes.reshape(-1, width),
                                                       scales.reshape(-1), expected_codes.reshape(-1, width),
                                                       expected_scales.reshape(-1)):
        values_ = source.float().tolist()
        low, high = rq.index_envelope_oracle(values_, bits, variant)
        got = rq.unpack_indices_ref(bytes(packed.tolist()), bits)
        ideal = rq.unpack_indices_ref(bytes(want.tolist()), bits)
        for index, (a, b) in enumerate(zip(got, ideal)):
            assert high[index] - low[index] <= 1 and low[index] <= a <= high[index] and low[index] <= b <= high[index]
            if low[index] == high[index]:
                assert a == b
        if got == ideal:
            # Norm-corrected scales depend on the codes: compare them where the codes agree.
            assert torch.allclose(scale, want_scale, rtol=3e-7, atol=1e-7)
    # Folded queries: the reference fold of the BF16 path's RoPE'd queries, to one BF16 rounding of FP32 sums.
    assert ulps(folded.cpu(), ref.fold_queries(q.cpu(), s.kw.cpu(), name).reshape(folded.shape)) <= 1


@pytest.mark.parametrize("name", FORMATS)
def test_prepared_scratch_holds_reference_decoded_bits(name):
    total = 300
    s = Stream(total, seed=12)
    _, _, st = run(name, s, [total])
    scratch = torch.full((4096, 2, ROTOR_PREPARED), float("nan"), dtype=torch.bfloat16, device=DEV)
    st.pos.fill_(total - 1)
    rotor = rotor_attention.Rotor(name, DEV)
    q = torch.zeros((1, 16, 512), dtype=torch.bfloat16, device=DEV)
    rotor_attention.full_prepared(q, st.raw[0], st.inv[0], st.pos, rotor, chunks=1, length=total, scratch=scratch)
    decoded = ref.decode(st.raw[0][:total].cpu(), st.inv[0][:total].cpu(), name).reshape(total, 2, ROTOR_PREPARED)
    assert torch.equal(scratch[:total].cpu(), decoded)
    assert torch.isnan(scratch[total:]).all()


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("mlx", [False, True])
def test_attention_matches_the_float64_l1_reference_and_bounds_the_bf16_oracle(name, mlx):
    total = 700                              # crosses a 512-key chunk
    s = Stream(total, seed=13)
    out, folded, st = run(name, s, [128] * 5 + [60], mlx=mlx)
    q, keys, values = bf16_operands(s, total, mlx)
    decoded = ref.decode(st.raw[0][:total].cpu(), st.inv[0][:total].cpu(), name)
    positions = torch.arange(total)
    l1 = ref.attention(folded.cpu().reshape(total, 16, 4, 128), decoded, positions, name)
    # Kernel rounding only: BF16 probabilities in P@V perturb each rotated coordinate by at most 2^-8 max|v'|
    # (attention_test.within_bf16's allowance, doubled for the fold), which the inverse rotation mixes with its
    # largest row abs sum; the BF16 output adds 2^-8 of the natural values.
    _, v_eff = ref.effective_kv(decoded, s.kw.cpu(), name)
    mixing = ref.rotation(name, inverse=True).abs().sum(0).max()
    bound = mixing * decoded[:, :, :4].double().abs().amax() * 2.0 ** -7 + v_eff.abs().amax() * 2.0 ** -8
    err = (out.cpu().double() - l1).abs()
    assert err.max() <= bound, (err.max().item(), bound.item())
    assert err.mean() <= bound / 16
    oracle = ref.oracle(q.cpu(), keys.cpu(), values.cpu(), positions)
    derived = ref.quantization_bound(q.cpu(), keys.cpu(), values.cpu(), decoded, s.kw.cpu(),
                                     folded.cpu().reshape(total, 16, 4, 128), positions, name)
    assert ((out.cpu().double() - oracle).abs().amax(-1) <= derived).all()


@pytest.mark.parametrize("name", FORMATS)
def test_every_forward_split_and_launch_produces_identical_bits(name):
    total = 1300
    s = Stream(total, seed=14)
    one = run(name, s, [1] * total)
    serial = run(name, s, [1] * 40 + [128] * 9 + [108])
    rng = random.Random(15)
    splits = []
    while sum(splits) < total:
        splits.append(min(rng.choice([1, 2, 3, 5, 16, 17, 100, 128]), total - sum(splits)))
    mixed = run(name, s, splits)
    for other in (serial, mixed):
        assert torch.equal(other[0], one[0]) and torch.equal(other[1], one[1])
        assert torch.equal(other[2].raw[0][:total], one[2].raw[0][:total])
        assert torch.equal(other[2].inv[0][:total], one[2].inv[0][:total])
    for sequential in (False, True):
        assert torch.equal(run(name, s, splits, sequential=sequential)[0], one[0])


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("start,rows", [(0, 1), (0, 17), (511, 2), (512, 33), (700, 1024), (1500, 5)])
def test_prepared_prompt_path_equals_codes_direct(name, start, rows):
    s = Stream(start + rows, seed=16)
    prefix = [start] if start else []
    direct = run(name, s, prefix + [rows])
    scratch = torch.full((4096, 2, ROTOR_PREPARED), float("nan"), dtype=torch.bfloat16, device=DEV)
    st = State(config(), DEV, 4096, rows=max(rows, start, 16), kv_format=name)
    if start:
        run(name, s, [start], state=st)
    prepared = run(name, s, [rows], state=st, scratch=scratch)
    assert torch.equal(prepared[0], direct[0][start:])
    assert torch.isnan(scratch[start + rows:]).all()


@pytest.mark.parametrize("name", FORMATS)
def test_rollback_and_snapshot_restore_continue_bit_identically(name):
    total = 400
    s = Stream(total, seed=17)
    reference = run(name, s, [1] * total)
    st = State(config(), DEV, 4096, rows=128, kv_format=name)
    run(name, s, [128, 100], state=st)
    snap = st.snapshot()
    run(name, s, [5], state=st)            # a rejected verify window: keep two rows
    st.rollback(230)
    tail = run(name, s, [5] * 34, state=st)
    assert torch.equal(tail[0], reference[0][230:400])
    fresh = State(config(), DEV, 4096, rows=128, kv_format=name)
    fresh.restore(snap)
    resumed = run(name, s, [16] * 10 + [12], state=fresh)
    assert torch.equal(resumed[0], reference[0][228:400])


@pytest.mark.parametrize("name", FORMATS)
def test_nonfinite_source_groups_store_nan_scales(name):
    s = Stream(8, seed=18)
    s.k[3, 5] = float("inf")                  # KV head 0, column 5 (part R) of position 3
    _, _, st = run(name, s, [8])
    # inv = 0: the infinite column becomes NaN (V group 0 and its RoPE partner in K_R); the other columns are zero.
    scales = st.inv[0][3, 0]
    assert torch.isnan(scales[0]) and torch.isnan(scales[4]) and torch.equal(scales[1:4], torch.zeros_like(scales[1:4]))
    assert torch.isfinite(st.inv[0][3, 1]).all() and torch.isfinite(st.inv[0][[0, 1, 2, 4, 5, 6, 7]]).all()


@pytest.mark.parametrize("name", FORMATS)
def test_target_forward_splits_and_graph_replays_equal_eager(name):
    model = target(kv_dtype=name)
    tokens = [(5 * i + 1) % 128 for i in range(700)]
    eager, split = model.make_state(1600, rows=128), model.make_state(1600, rows=128)
    assert eager.kv_format == name and eager.raw.dtype == torch.uint8
    whole = model.forward(tokens[:600], model.make_state(1600, rows=600), output_taps=False)
    pieces = [model.forward(tokens[i:i + 100], split, output_taps=False) for i in range(0, 600, 100)]
    assert torch.equal(whole.logits, torch.cat([p.logits for p in pieces]))
    staged = model.make_state(1600, rows=128)
    for state in (eager, staged):
        for i in range(0, 500, 125):
            model.forward(tokens[i:i + 125], state, output_logits=False, output_taps=False)
    graphs = Graphs(model, staged, max_rows=5, span=1)
    generator = torch.Generator().manual_seed(4)
    for round_ in range(40):
        rows = 1 + round_ % 5
        step = torch.randint(0, 128, (rows,), generator=generator).tolist()
        expected = model.forward(step, eager, output_taps=False, trusted_tokens=True)
        got = graphs.forward(step, staged, output_taps=False)
        assert torch.equal(got.hidden, expected.hidden) and torch.equal(got.logits, expected.logits)
        keep = expected.start_position + 1 + round_ % rows
        eager.rollback(keep)
        staged.rollback(keep)
    assert len({key[1] for key in graphs.graphs}) > 1
    with pytest.raises(ValueError, match="cache policy"):
        target().forward([1], eager)
