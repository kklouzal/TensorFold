"""Gemma 4 SM70 quantized full-attention KV (gemma4.cu FMT 8 / 11) against Flash Next's RotorQuant codec.

Independent oracle: the SM70 RotorQuant codec extension (rotorquant_q4_native: encode/rotate/decode). The writer
(qkv_prep) must store exactly the codec's bytes for the same FP32 rows and rotate queries exactly as the codec's
rotation; the reader (attn) must equal FP64 attention over the codec's decoded FP16 operands, rotated back.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="needs an SM70 GPU")

D = 512
FORMATS = [8, 11]


@pytest.mark.parametrize("rows,history,slots,out_dtype", [
    pytest.param(1, 7506, 262400, torch.float32, id="serial-logical-context"),
    pytest.param(337, 7505, 7680, torch.float16, id="prefill-tail"),
    pytest.param(8, 313, 512, torch.float32, id="small-cut"),
    pytest.param(9, 313, 512, torch.float16, id="large-cut"),
])
def test_calibrated_mixed_kv_matches_independent_causal_reference(rows, history, slots, out_dtype):
    from gemma4_mixed_kv_diagnostic import Q4, Q8, compare_mixed_kv
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq
    from tensorfold.cuda.sm70.gemma4_native import extension

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(934 + rows)
    # Same strided FP32 matmul result, partial RoPE and mode-0 shared K/V
    # projection for both native writers. Preserve both signs of input zero.
    backing = torch.randn((history, 3 * D + 32), generator=generator, dtype=torch.float32, device=device)
    x = backing[:, :3 * D]
    x[0, 2 * D::2], x[0, 2 * D + 1::2] = 0.0, -0.0
    original = backing.clone()
    qw = ((torch.rand(D, generator=generator, device=device) + 0.5) * .25).bfloat16()
    kw = (torch.rand(D, generator=generator, device=device) + 0.5).bfloat16()
    inverse = 1e6 ** -(torch.arange(D // 2, dtype=torch.float32, device=device) * 2 / D)
    inverse[D // 8:] = 0
    result, bases = compare_mixed_kv(extension(), x, qw, kw, inverse, query_rows=rows, slots=slots,
                                     output_dtype=out_dtype)
    assert torch.equal(backing.view(torch.int32), original.view(torch.int32))
    assert set(result) == {(Q4, Q4), (Q8, Q8), (Q8, Q4), (Q4, Q8)}
    assert not torch.equal(bases[Q4].maxima, bases[Q8].maxima)
    for basis in bases.values():
        # The unwritten, visited chunk tail is native centroid[0] times +0.
        # Densifying it as ordinary +0 would change an operand's bits.
        for plane in (basis.k, basis.v):
            assert plane.size(0) > history
            assert bool((plane[0] == 0).all())
            assert bool((plane[history:].view(torch.int16) == -32768).all())

    # Reference scores in FP64 for first/last query from exactly the observed
    # half operands. Apply the V codec to the reference weighted sum.
    selected = [0] if rows == 1 else [0, rows - 1]
    position = torch.tensor(selected, device=device) + history - rows
    causal = torch.arange(history, device=device)[None] <= position[:, None]
    status = torch.tensor([0, -2], dtype=torch.int32, device=device)
    for key_format, value_format in ((Q8, Q4), (Q4, Q8)):
        key, value = bases[key_format], bases[value_format]
        scores = key.q[selected].double() @ key.k[:history, 0].double().T
        p = torch.softmax(scores.masked_fill(~causal[:, None], -torch.inf), dim=-1)
        rotated = (p @ value.v[:history, 0].double()).float()
        ref = rq.rotate(rotated, torch.empty_like(rotated), codec=value_format, inverse=True, status=status)
        assert int(status[0]) == 0
        out = result[key_format, value_format][selected].view(-1, 2, D)
        assert out.dtype == out_dtype
        err = ((out.double() - ref.double()).abs().max() / ref.double().abs().max()).item()
        assert err < 3e-3, f"K{key_format}/V{value_format}: relative error {err:.3g}"
        assert not torch.equal(result[key_format, value_format], result[key_format, key_format])


@pytest.mark.parametrize("bad_format", [8, 11])
def test_mixed_kv_stops_before_cross_format_if_stock_calibration_fails(bad_format):
    from gemma4_mixed_kv_diagnostic import compare_mixed_kv
    from tensorfold.cuda.sm70.gemma4_native import extension

    ext = extension()
    calls = []

    class Fault:
        qkv_prep = staticmethod(ext.qkv_prep)

        def attn(self, *args):
            fmt = args[-1]
            calls.append(fmt)
            ext.attn(*args)
            if fmt == bad_format:
                args[-2][0, 0] += 1.0

    device = torch.device("cuda")
    x = torch.ones((7, 3 * D), dtype=torch.float32, device=device)
    norm = torch.ones(D, dtype=torch.bfloat16, device=device)
    inverse = torch.zeros(D // 2, dtype=torch.float32, device=device)
    # Aliasing read-only Q/K norms is valid. Calibration fails solely on the
    # tampered typed native output, before either mixed arm can launch.
    with pytest.raises(ValueError, match=f"format {bad_format} dense calibration changed the typed stock output"):
        compare_mixed_kv(Fault(), x, norm, norm, inverse, query_rows=1, slots=256, output_dtype=torch.float32)
    assert calls == ([11, 0] if bad_format == 11 else [11, 0, 8, 0])


def test_mixed_kv_writer_input_guards_precede_native_launch(monkeypatch):
    from gemma4_mixed_kv_diagnostic import compare_mixed_kv

    device = torch.device("cuda")
    x = torch.zeros((7, 3 * D), dtype=torch.float32, device=device)
    norm = torch.ones(D, dtype=torch.bfloat16, device=device)
    inverse = torch.zeros(D // 2, dtype=torch.float32, device=device)

    def compare(projection=x, q_norm=norm, freq=inverse, **kwargs):
        controls = {"query_rows": 1, "slots": 256, "output_dtype": torch.float32} | kwargs
        # No extension loaded. Entering an operation on these inputs is a test failure.
        return compare_mixed_kv(None, projection, q_norm, norm, freq, **controls)

    with pytest.raises(ValueError, match="nonoverlapping"):
        compare(x.as_strided(x.shape, (D, 1)))
    with pytest.raises(ValueError, match="nonoverlapping"):
        compare(torch._neg_view(x))
    with pytest.raises(ValueError, match="norms and RoPE"):
        compare(q_norm=norm.float())
    with pytest.raises(ValueError, match="norms and RoPE"):
        compare(freq=inverse.cpu())
    for controls in ({"query_rows": True}, {"query_rows": 8}, {"slots": 255}):
        with pytest.raises(ValueError, match="full padded linear extent"):
            compare(**controls)
    for controls in ({"output_dtype": torch.bfloat16}, {"eps": float("nan")}, {"eps": 1e-60}):
        with pytest.raises(ValueError, match="FP32 RMS epsilon"):
            compare(**controls)
    for value in (float("inf"), float("nan"), 2.0**59):
        poisoned = x.clone()
        poisoned[0, 0] = value
        with pytest.raises(ValueError, match="out-of-range QKV"):
            compare(poisoned)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="current eager CUDA stream"):
        compare()


def test_mixed_kv_rejects_native_codec_poison_before_attention():
    from gemma4_mixed_kv_diagnostic import compare_mixed_kv
    from tensorfold.cuda.sm70.gemma4_native import extension

    class WriterOnly:
        qkv_prep = staticmethod(extension().qkv_prep)

    device = torch.device("cuda")
    x = torch.ones((7, 3 * D), dtype=torch.float32, device=device)
    qw = torch.ones(D, dtype=torch.bfloat16, device=device)
    kw = torch.full_like(qw, 2.0**120)
    inverse = torch.zeros(D // 2, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="format 11 stock cache could not be decoded"):
        compare_mixed_kv(WriterOnly(), x, qw, kw, inverse, query_rows=1, slots=256, output_dtype=torch.float32)


def test_mixed_kv_keeps_native_writer_and_reader_format_guards():
    from tensorfold.cuda.sm70.gemma4_native import extension

    ext, device = extension(), torch.device("cuda")
    x = torch.zeros((1, 3 * D), dtype=torch.float32, device=device)
    qw = torch.ones(D, dtype=torch.bfloat16, device=device)
    inverse = torch.zeros(D // 2, dtype=torch.float32, device=device)
    where = torch.zeros(1, dtype=torch.int32, device=device)
    q = torch.zeros((1, 2, D), dtype=torch.float16, device=device)
    k = torch.zeros((256, _row_bytes(11)), dtype=torch.uint8, device=device)
    v = torch.zeros_like(k)
    kt, vt = _tab(k), _tab(v)
    with pytest.raises(RuntimeError, match="quantized KV .*format 8 or 11"):
        ext.qkv_prep(x, 1, 2, D, 0, qw, qw, inverse, where, where, q, kt, vt, None, 0, 1e-6, 9)
    seg, tiles = _segs([(0, 0, 1)], 2)
    po = torch.zeros((1, 16, D), dtype=torch.float32, device=device)
    pm = torch.zeros((1, 16), dtype=torch.float32, device=device)
    pl = torch.zeros_like(pm)
    out = torch.full((1, 2 * D), -0.0, dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError, match="quantized KV .*format 8 or 11"):
        ext.attn(q, 2, D, kt, vt, None, seg, tiles, True, 256, 0, 0, 1.0, 4, 1, po, pm, pl, out, 9)
    assert bool(out.signbit().all()) and not bool(out.any())
    assert all(not bool(tensor.any()) for tensor in (q, k, v, po, pm, pl))


def _row_bytes(fmt):
    return D + 4 * (D // 128) if fmt == 8 else D // 2 + 4 * (D // 128)


def _code_bytes(fmt):
    return D if fmt == 8 else D // 2


def _split(rows, fmt):
    """Cache rows [C, row bytes] -> the codec's (codes [C, 1, code bytes], metadata FP32 words [C, 1, D / 128])."""
    cb = _code_bytes(fmt)
    codes = rows[:, :cb].contiguous().view(-1, 1, cb)
    scales = rows[:, cb:].contiguous().view(torch.float32).view(-1, 1, D // 128)
    return codes, scales


def _tab(*tensors):
    return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device="cuda")


def _segs(segments, H):
    tiles, row0 = [], 0
    for g, (_, _, rows) in enumerate(segments):
        tiles += [(g, r) for r in range(0, rows * H, 16)]
    width = max(len(segments), len(tiles))
    t = torch.zeros(6, width, dtype=torch.int32)
    for g, (slot, pos, rows) in enumerate(segments):
        t[0, g], t[1, g], t[2, g], t[3, g] = slot, pos, rows, row0
        row0 += rows
    for i, (g, r) in enumerate(tiles):
        t[4, i], t[5, i] = g, r
    return t.cuda(), len(tiles)


@pytest.mark.parametrize("fmt", FORMATS)
def test_writer_stores_codec_bytes_and_rotates_queries(fmt):
    """qkv_prep with FMT: K/V rows equal the codec's encoding of the FP32 rows bitwise, queries equal the codec's
    rotation of the FP32 queries bitwise. Head 0 is fed the K input with qw == kw, so its FP32 query output is the
    exact FP32 key the writer encodes; v_mode 2 stores the raw FP32 V input."""
    from tensorfold.cuda.sm70.gemma4_native import extension
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq
    ext = extension()
    dev = torch.device("cuda")
    torch.manual_seed(5)
    M, Hq, cap = 37, 2, 512
    x = torch.randn(M, (Hq + 2) * D, device=dev)
    x[:, (Hq + 1) * D:] *= torch.rand(M, 1, device=dev) * 30          # V rows over a range of scales
    x[3, (Hq + 1) * D:] = 0                                           # all-zero group rows
    x[:, :D] = x[:, Hq * D:(Hq + 1) * D]                              # head 0 = the key input
    w = (torch.rand(D, device=dev) + 0.5).bfloat16()
    inv = (1e6 ** -(torch.arange(0, D, 2, device=dev).float() / D))
    inv[D // 8:] = 0                                                  # partial rotary as the full layers
    pos = torch.arange(100, 100 + M, dtype=torch.int32, device=dev)
    slot = torch.zeros(M, dtype=torch.int32, device=dev)
    q32 = torch.empty(M, Hq, D, device=dev)
    k16 = torch.zeros(cap, D, dtype=torch.float16, device=dev); v16 = torch.zeros_like(k16)
    ext.qkv_prep(x, M, Hq, D, 2, w, w, inv, pos, slot, q32, _tab(k16), _tab(v16), None, 0, 1e-6, 0)
    rb = _row_bytes(fmt)
    kq = torch.zeros(cap, rb, dtype=torch.uint8, device=dev); vq = torch.zeros_like(kq)
    qr = torch.empty(M, Hq, D, device=dev)
    ext.qkv_prep(x, M, Hq, D, 2, w, w, inv, pos, slot, qr, _tab(kq), _tab(vq), None, 0, 1e-6, fmt)
    status = torch.tensor([0, -2], dtype=torch.int32, device=dev)
    for name, src, got in (("K", q32[:, 0:1].contiguous(), kq), ("V", x[:, None, (Hq + 1) * D:].contiguous(), vq)):
        codes = torch.zeros(M, 1, _code_bytes(fmt), dtype=torch.uint8, device=dev)
        scales = torch.zeros(M, 1, D // 128, device=dev)
        rq.encode(src, codes, scales, codec=fmt, status=status)
        mine_codes, mine_scales = _split(got[100:100 + M], fmt)
        assert torch.equal(mine_codes, codes), f"{name} codes"
        assert torch.equal(mine_scales.view(torch.int32), scales.view(torch.int32)), f"{name} scales"
    assert int(status[0]) == 0, "codec reported an encoding error"
    assert not kq[:100].any() and not kq[100 + M:].any(), "rows outside the written positions changed"
    rot = torch.empty_like(q32)
    rq.rotate(q32, rot, codec=fmt)
    assert torch.equal(qr.view(torch.int32), rot.view(torch.int32)), "query rotation"


@pytest.mark.parametrize("case", ["valid", "poisoned", "wrong-coordinate"])
def test_q4_v_observer_preserves_stock_writer_bytes(case):
    """Synthetic boundary controls only, independent of the real score-tape replay."""
    from gemma4_v_only_q4_diagnostic import recode_v, replay_attention
    from tensorfold.cuda.sm70.gemma4_native import extension

    ext = extension()
    device = torch.device("cuda")
    torch.manual_seed(18)
    rows, heads, cap, start, first, count = 11, 2, 256, 230, 3, 5
    x = torch.randn(rows, (heads + 1) * D, device=device)
    x[first, heads * D:heads * D + 64] = 0
    if case == "poisoned":
        x[first + 1, heads * D] = float("nan")
    qw = (torch.rand(D, device=device) + 1).bfloat16()
    kw = (torch.rand(D, device=device) + 1).bfloat16()
    freq = torch.ones(D // 2, device=device)
    freq[D // 8:] = 0
    pos = torch.arange(start, start + rows, dtype=torch.int32, device=device)
    slots = torch.ones_like(pos)
    stock_q = torch.full((rows, heads, D), float("nan"), dtype=torch.float16, device=device)
    observed_q = torch.empty_like(stock_q)
    stock_k = [torch.zeros(cap, _row_bytes(11), dtype=torch.uint8, device=device) for _ in range(2)]
    stock_v = [torch.zeros_like(t) for t in stock_k]
    observed_k, observed_v = [torch.zeros_like(t) for t in stock_k], [torch.zeros_like(t) for t in stock_v]
    stock_kt, stock_vt = _tab(*stock_k), _tab(*stock_v)
    ext.qkv_prep(x, rows, heads, D, 0, qw, kw, freq, pos, slots, stock_q, stock_kt, stock_vt,
                 None, 0, 1e-6, 11)
    # Pointer tables stay alive through the observation and readback.
    kt, vt = _tab(*observed_k), _tab(*observed_v)
    values, coordinates = ext._qkv_prep_observe_q4_v(
        x, qw, kw, freq, pos, slots, observed_q, kt, vt, 1e-6, first, count,
        start + first + (case == "wrong-coordinate"), 1)
    assert coordinates.tolist() == [[p, 1] for p in range(start + first, start + first + count)]
    assert torch.equal(stock_q.view(torch.int16), observed_q.view(torch.int16))
    for stock, observed in zip(stock_k + stock_v, observed_k + observed_v):
        assert torch.equal(stock, observed)
    stock = stock_v[1][start + first:start + first + count]
    if case == "wrong-coordinate":
        assert values.isnan().all()
        return
    if case == "poisoned":
        assert not values[1].isfinite().all()
        assert stock[1, 256:].view(torch.float16).isnan().all()
        with pytest.raises(ValueError, match="nonfinite source"):
            recode_v(values, stock)
        return
    assert values.isfinite().all() and not values[0, :64].any()
    alternate = recode_v(values, stock)
    assert alternate.shape == stock.shape
    assert torch.equal(alternate[0, :32], stock[0, :32])
    assert torch.equal(alternate[0, 256:258], stock[0, 256:258])
    seg, tiles = _segs([(1, start, rows)], heads)
    po = torch.empty((1, tiles * 16, D), device=device)
    pm = torch.empty((1, tiles * 16), device=device)
    pl = torch.empty_like(pm)
    out = torch.empty((rows, heads * D), device=device)
    ext.attn(stock_q, heads, D, stock_kt, stock_vt, None, seg, tiles, False, cap, 0, 0, 1.0,
             1, 1, po, pm, pl, out, 11)
    changed_v = stock_v[1].clone()
    changed_v[start + first:start + first + count] = alternate
    replay_attention(ext, stock_q, stock_k[1], stock_v[1], changed_v, pm, pl, out, seg=seg, slot=1,
                     slots=cap, small=False, tiles=tiles, chunks=1, splits=1, valid_rows=start + rows)



@pytest.mark.parametrize("rows,start,slots,output_dtype", [
    pytest.param(1, 7505, 262400, torch.float32, id="serial-logical-context"),
    pytest.param(337, 7168, 7680, torch.float16, id="prefill-tail"),
])
def test_q4_fixed_qk_raw_v_reference(rows, start, slots, output_dtype, monkeypatch):
    """The calibrated raw V path uses the stock geometry and never visits raw V on control failure."""
    from gemma4_v_only_q4_diagnostic import capture_live_partials, fixed_qk_raw_v_reference
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq
    from tensorfold.cuda.sm70.gemma4_native import extension

    ext, device = extension(), torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(881 + rows)
    valid = start + rows
    status = torch.tensor([0, -2], dtype=torch.int32, device=device)
    packed = []
    raw_v = torch.randn((valid, D), generator=generator, device=device)
    raw_v[0] = 0
    for raw in (torch.randn((valid, D), generator=generator, device=device) * .25, raw_v):
        codes = torch.empty((valid, 1, D // 2), dtype=torch.uint8, device=device)
        scales = torch.empty((valid, 1, D // 128), dtype=torch.float32, device=device)
        rq.encode(raw[:, None, :], codes, scales, codec=11, status=status)
        assert int(status[0]) == 0
        plane = torch.zeros((slots, _row_bytes(11)), dtype=torch.uint8, device=device)
        plane[:valid, :D // 2] = codes.view(valid, -1)
        plane[:valid, D // 2:] = scales.view(torch.uint8).view(valid, -1)
        packed.append(plane)
    k, v = packed
    raw_q = torch.randn((rows, 2, D), generator=generator, device=device)
    q = torch.empty_like(raw_q, dtype=torch.float16)
    rq.rotate(raw_q, q, codec=11, status=status)
    assert int(status[0]) == 0

    slot = 1
    seg, tiles = _segs([(slot, start, rows)], 2)
    small = rows <= 8
    chunks = slots // (64 if small else 256)
    splits = min(chunks, (160 + tiles - 1) // tiles)
    shape = splits, tiles * 16
    po = torch.empty((*shape, D), dtype=torch.float32, device=device)
    pm = torch.empty(shape, dtype=torch.float32, device=device)
    pl = torch.empty_like(pm)
    out = torch.empty((rows, 2 * D), dtype=output_dtype, device=device)
    kt = torch.tensor([0, k.data_ptr()], dtype=torch.int64, device=device)
    vt = torch.tensor([0, v.data_ptr()], dtype=torch.int64, device=device)
    ext.attn(q, 2, D, kt, vt, None, seg, tiles, small, slots, 0, 0, 1.0, chunks, splits, po, pm, pl, out, 11)
    live_po = capture_live_partials(po, pl)
    assert 0 < live_po.size(0) < pl.numel()  # The stock capture includes inactive split/row pairs.
    geometry = dict(seg=seg, slot=slot, slots=slots, small=small, tiles=tiles, chunks=chunks,
                    splits=splits, valid_rows=valid)
    reference = fixed_qk_raw_v_reference(ext, q, k, v, raw_v, pm, pl, live_po, out, **geometry)
    assert reference.shape == out.shape and reference.dtype == output_dtype and reference.isfinite().all()
    assert not torch.equal(reference.view(torch.uint8), out.view(torch.uint8))

    if rows != 1:  # Keep negative controls on the smaller allocation.
        def forbid_rotation(*_args, **_kwargs):
            pytest.fail("a failed live PV control reached rotation")

        tampered = live_po.clone()
        tampered[0, 0] += 1
        monkeypatch.setattr(rq, "rotate", forbid_rotation)
        with pytest.raises(ValueError, match="live PV partials"):
            fixed_qk_raw_v_reference(ext, q, k, v, raw_v, pm, pl, tampered, out, **geometry)
        with pytest.raises(ValueError, match="full backing storage"):
            fixed_qk_raw_v_reference(ext, q, k[:-1], v[:-1], raw_v, pm, pl, live_po, out, **geometry)


def test_q4_raw_k_capture_validates_stock_writer_before_launch(monkeypatch):
    from types import SimpleNamespace

    import gemma4_k_only_q4_diagnostic as key
    import gemma4_v_only_q4_diagnostic as value
    from tensorfold.families.gemma4.sm70.target import PROMPT_ROWS

    device = torch.device("cuda")
    rows, start, capacity, eps = 2, 7, 32, 1e-6
    tokens = (19, 31)
    monkeypatch.setattr(value, "crl07_tokens", lambda _: (0,) * start + tokens + (0,))
    frame = value.CaptureFrame(0, 0, start, tokens)
    x = torch.empty((rows, 3 * D), dtype=torch.float32, device=device)
    n = torch.empty(D, dtype=torch.bfloat16, device=device)
    kw = torch.empty_like(n)
    inv = torch.empty(D // 2, dtype=torch.float32, device=device)
    pos = torch.arange(start, start + rows, dtype=torch.int32, device=device)
    slots = torch.zeros_like(pos)
    ids = torch.tensor(tokens, dtype=torch.int32, device=device)
    q_scratch = torch.empty(rows * 6 * D, dtype=torch.float16, device=device)
    q = q_scratch[:rows * 2 * D].view(rows, 2, D)
    backing = torch.zeros((1, 2, capacity, _row_bytes(11)), dtype=torch.uint8, device=device)
    kt, vt = _tab(backing[0, 0]), _tab(backing[0, 1])
    pool = SimpleNamespace(fmt=11, slots=1, full_layers=1, full=[backing], capacity=[capacity],
                           fk_tab=kt[None], fv_tab=vt[None])
    layer = SimpleNamespace(sliding=False, norms={"q": n, "k": kw})
    launched = []
    ext = SimpleNamespace(qkv_prep=lambda *args: launched.append(args))
    target = SimpleNamespace(rank=0, world=8, pool=pool, prompt_rows=PROMPT_ROWS, _layer_index=[0],
                             w=SimpleNamespace(layers=[layer], expert_width=176),
                             c=SimpleNamespace(eps=eps, moe_width=704), inverse={"full": inv}, ext=ext,
                             _scratch={("q", torch.float16): q_scratch})
    layout = SimpleNamespace(count=1, rows=rows, positions=[start], slots=[0], row_pos=pos, row_slot=slots, ids32=ids)
    args = (x, rows, 2, D, 0, n, kw, inv, pos, slots, q, kt, vt, None, 0, eps, 11)

    overlapping_projection = q_scratch.view(torch.float32).view_as(x)
    retained_rows = backing[0, 0, 16:].flatten()
    cached_q = retained_rows[:q.numel() * q.element_size()].view(torch.float16).view_as(q)
    tail_q = q_scratch[-q.numel():].view_as(q)
    for index, bad, error in ((0, x[:, :1], "FP32 QKV projection"),
                              (10, q.double(), "format-11 QKV writer buffers"),
                              (8, pos.cpu(), "format-11 QKV writer buffers"),
                              (0, overlapping_projection, "writer buffers overlap"),
                              (10, cached_q, "target's Q scratch allocation"),
                              (10, tail_q, "target's Q scratch allocation")):
        with pytest.raises(ValueError, match=error):
            key.capture_raw_k(frame, target, layout, None, args[:index] + (bad,) + args[index + 1:])
        assert not launched

    vt[0] = backing[0, 0].data_ptr()
    with pytest.raises(ValueError, match="live cache"):
        key.capture_raw_k(frame, target, layout, None, args)
    assert not launched
    vt[0] = backing[0, 1].data_ptr()

    def recovered(owner, projection, norm, frequency, positions, packed, epsilon):
        assert owner is ext and projection is x and norm is kw and frequency is inv and positions is pos
        assert packed.data_ptr() == backing[0, 0, start].data_ptr() and packed.shape == (rows, _row_bytes(11))
        assert epsilon == eps
        return packed

    monkeypatch.setattr(key, "recover_raw_k", recovered)
    key.capture_raw_k(frame, target, layout, None, args)
    assert len(launched) == 1 and all(sent is original for sent, original in zip(launched[0], args, strict=True))


@pytest.mark.parametrize("rows,output_dtype", [(1, torch.float32), (17, torch.float16)])
def test_q4_fixed_qv_raw_k_reference(rows, output_dtype, monkeypatch):
    """Recover real writer K, calibrate stock, and replace only K in the working basis."""
    from gemma4_k_only_q4_diagnostic import fixed_qv_raw_k_reference, recover_raw_k
    from gemma4_v_only_q4_diagnostic import capture_live_partials
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq
    from tensorfold.cuda.sm70.gemma4_native import extension

    ext, device = extension(), torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(1940 + rows)
    valid, slot, slots = 277, 1, 512
    start = valid - rows
    fp32 = torch.randn((valid, 3 * D), generator=generator, device=device)
    qw = (0.5 + torch.rand(D, generator=generator, device=device)).bfloat16()
    kw = (0.5 + torch.rand(D, generator=generator, device=device)).bfloat16()
    inv = 1e6 ** -(torch.arange(0, D, 2, device=device).float() / D)
    inv[D // 8:] = 0
    positions = torch.arange(valid, dtype=torch.int32, device=device)
    slot_ids = torch.full_like(positions, slot)
    all_q = torch.empty(valid, 2, D, dtype=torch.float16, device=device)
    k = torch.zeros(slots, _row_bytes(11), dtype=torch.uint8, device=device)
    v = torch.zeros_like(k)
    kt = torch.tensor([0, k.data_ptr()], dtype=torch.int64, device=device)
    vt = torch.tensor([0, v.data_ptr()], dtype=torch.int64, device=device)
    eps = 1e-6
    ext.qkv_prep(fp32, valid, 2, D, 0, qw, kw, inv, positions, slot_ids, all_q, kt, vt, None, 0, eps, 11)
    raw = recover_raw_k(ext, fp32, kw, inv, positions, k[:valid], eps)
    suffix = recover_raw_k(ext, fp32[start:], kw, inv, positions[start:], k[start:valid], eps)
    assert torch.equal(suffix.view(torch.int32), raw[start:].view(torch.int32))
    corrupt = k[:valid].clone()
    corrupt[-1, 0] ^= 1
    with pytest.raises(ValueError, match="actual format-11 codes and scales"):
        recover_raw_k(ext, fp32, kw, inv, positions, corrupt, eps)
    with pytest.raises(ValueError, match="contiguous writer span"):
        recover_raw_k(ext, fp32, kw, inv, positions.roll(1), k[:valid], eps)

    q = all_q[start:]
    seg, tiles = _segs([(slot, start, rows)], 2)
    small = rows <= 8
    chunk = 64 if small else 256
    chunks = slots // chunk
    splits = min(chunks, (160 + tiles - 1) // tiles)
    shape = splits, tiles * 16
    po = torch.empty((*shape, D), dtype=torch.float32, device=device)
    pm = torch.empty(shape, dtype=torch.float32, device=device)
    pl = torch.empty_like(pm)
    out = torch.empty((rows, 2 * D), dtype=output_dtype, device=device)

    def attend(keys, values, out, fmt):
        ext.attn(q, 2, D, keys, values, None, seg, tiles, small, slots, 0, 0, 1.0,
                 chunks, splits, po, pm, pl, out, fmt)

    attend(kt, vt, out, 11)
    live = capture_live_partials(po, pl)
    orig = q.clone(), k.clone(), v.clone()
    geometry = dict(seg=seg, slot=slot, slots=slots, small=small, tiles=tiles, chunks=chunks, splits=splits,
                    valid_rows=valid)
    result = fixed_qv_raw_k_reference(ext, q, k, v, raw, pm, pl, live, out, **geometry)
    assert result.dtype == out.dtype and result.isfinite().all()
    assert not torch.equal(result.view(torch.uint8), out.view(torch.uint8))
    assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(orig, (q, k, v), strict=True))

    bad_pl = pl.clone()
    bad_pl[0, 0] += 1
    with monkeypatch.context() as patched:
        def fail_rotation(*_args, **_kwargs):
            pytest.fail("a wrong stock normalizer reached K replacement")

        patched.setattr(rq, "rotate", fail_rotation)
        with pytest.raises(ValueError, match="native split normalizers"):
            fixed_qv_raw_k_reference(ext, q, k, v, raw, pm, bad_pl, live, out, **geometry)

    # Construct the two dense operands explicitly, retaining the packed V
    # decoding even though it originated from the same pre-norm projection.
    visited = (valid + chunk - 1) // chunk * chunk
    kd = torch.zeros((slots, 1, D), dtype=torch.float16, device=device)
    vd = torch.zeros_like(kd)
    status = torch.tensor([0, -2], dtype=torch.int32, device=device)
    for packed, dense in ((k, kd), (v, vd)):
        codes, scales = _split(packed[:visited], 11)
        rq.decode(codes, scales, dense[:visited], codec=11, inverse=False, status=status)
    rq.rotate(raw[:, None, :], kd[:valid], codec=11, inverse=False, status=status)
    expected_rotated = torch.empty_like(out, dtype=torch.float32)
    expected = torch.empty_like(out)
    dense_kt = torch.tensor([0, kd.data_ptr()], dtype=torch.int64, device=device)
    dense_vt = torch.tensor([0, vd.data_ptr()], dtype=torch.int64, device=device)
    attend(dense_kt, dense_vt, expected_rotated, 0)
    rq.rotate(expected_rotated.view(-1, 1, D), expected.view(-1, 1, D), codec=11, inverse=True, status=status)
    assert int(status[0]) == 0
    assert torch.equal(expected.view(torch.uint8), result.view(torch.uint8))


def _fill(fmt, S, length, scale, dev):
    """A linear cache of S rows: the first `length` rows the codec's encoding of random FP32 K/V, later rows zero.
    Returns (rows, decoded rotated-basis FP16 operands [S, D])."""
    src = torch.randn(length, 1, D, device=dev) * scale
    codes = torch.zeros(S, 1, _code_bytes(fmt), dtype=torch.uint8, device=dev)
    scales = torch.zeros(S, 1, D // 128, device=dev)
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq
    rq.encode(src, codes, scales, codec=fmt, rows=length)
    rows = torch.cat([codes.view(S, -1), scales.view(S, -1).view(torch.uint8)], 1).contiguous()
    dec = torch.empty(S, 1, D, dtype=torch.float16, device=dev)
    rq.decode(codes, scales, dec, codec=fmt)
    return rows, dec.view(S, D)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("rows,length", [(1, 3000), (5, 3000), (6, 700), (300, 700), (1024, 1536)])
def test_attention_matches_fp64_over_decoded_operands(fmt, rows, length):
    """Causal attention over quantized K/V equals FP64 attention of the rotated query against the codec's decoded
    FP16 K/V, rotated back by the codec (FP16 operands, FP32 accumulation: same bound as the FP16 cache test)."""
    from tensorfold.cuda.sm70.gemma4_native import extension
    from tensorfold.cuda.sm70 import rotorquant_q4_native as rq
    ext = extension()
    dev = torch.device("cuda")
    torch.manual_seed(7 + rows)
    H = 2
    S = -(-(length + 16) // 256) * 256
    kr, kd = _fill(fmt, S, length, 0.2, dev)
    vr, vd = _fill(fmt, S, length, 1.0, dev)
    q = torch.randn(rows, H, D, device=dev)
    qrot = torch.empty_like(q)
    rq.rotate(q, qrot, codec=fmt)
    q16 = qrot.half()
    pos0 = length - rows
    R = rows * H
    small = R <= 16
    chunks = S // (64 if small else 256)
    seg, tiles = _segs([(0, pos0, rows)], H)
    qpos = torch.tensor([pos0 + r // H for r in range(R)], device=dev)
    s = q16.view(R, D).double() @ kd.double().T
    mask = torch.arange(S, device=dev)[None] <= qpos[:, None]
    ref_rot = torch.softmax(s.masked_fill(~mask, float("-inf")), -1) @ vd.double()
    ref = torch.empty(R, 1, D, device=dev)
    rq.rotate(ref_rot.float().view(R, 1, D), ref, codec=fmt, inverse=True)
    for splits in (1, min(chunks, 7)):
        po = torch.empty(splits, tiles * 16, D, device=dev)
        pm = torch.empty(splits, tiles * 16, device=dev); pl = torch.empty_like(pm)
        out = torch.empty(R, D, device=dev)
        ext.attn(q16.view(R, D), H, D, _tab(kr), _tab(vr), None, seg, tiles, small, S, 0, 0, 1.0, chunks, splits,
                 po, pm, pl, out, fmt)
        err = ((out.double() - ref.view(R, D).double()).abs().max() / ref.double().abs().max()).item()
        assert err < 3e-3, f"splits {splits}: relative error {err:.3g}"


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n", [1, 5, 300])
def test_attention_segments_equal_single_stream_calls(fmt, n):
    """Several streams' segments in one quantized launch equal each stream's own launch (bitwise)."""
    from tensorfold.cuda.sm70.gemma4_native import extension
    ext = extension()
    dev = torch.device("cuda")
    torch.manual_seed(13)
    H, S = 2, 3072
    lengths = [700, 3000, 64, 1500]
    caches = [(_fill(fmt, S, S, 0.2, dev)[0], _fill(fmt, S, S, 1.0, dev)[0]) for _ in lengths]
    q = torch.randn(len(lengths) * n, H, D, device=dev).half()
    small = n * H <= 16
    chunks = S // (64 if small else 256)
    splits = min(chunks, 9)
    seg, tiles = _segs([(g, L, n) for g, L in enumerate(lengths)], H)
    po = torch.empty(splits, tiles * 16, D, device=dev); pm = torch.empty(splits, tiles * 16, device=dev)
    pl = torch.empty_like(pm)
    out = torch.empty(len(lengths) * n * H, D, device=dev)
    ext.attn(q.view(-1, D), H, D, _tab(*(k for k, _ in caches)), _tab(*(v for _, v in caches)), None, seg, tiles,
             small, S, 0, 0, 1.0, chunks, splits, po, pm, pl, out, fmt)
    for g, L in enumerate(lengths):
        one, t1 = _segs([(0, L, n)], H)
        po1 = torch.empty(splits, t1 * 16, D, device=dev); pm1 = torch.empty(splits, t1 * 16, device=dev)
        pl1 = torch.empty_like(pm1)
        ref = torch.empty(n * H, D, device=dev)
        ext.attn(q[g * n:(g + 1) * n].reshape(-1, D).contiguous(), H, D, _tab(caches[g][0]), _tab(caches[g][1]),
                 None, one, t1, small, S, 0, 0, 1.0, chunks, splits, po1, pm1, pl1, ref, fmt)
        assert torch.equal(out[g * n * H:(g + 1) * n * H].view(torch.int32), ref.view(torch.int32))


def test_formats_refuse_unsupported_caches():
    from tensorfold.cuda.sm70.gemma4_native import extension
    ext = extension()
    dev = torch.device("cuda")
    x = torch.zeros(1, 4 * 256, device=dev)
    w = torch.ones(256, device=dev).bfloat16()
    inv = torch.zeros(128, device=dev)
    one = torch.zeros(1, dtype=torch.int32, device=dev)
    ring = torch.zeros(2048, 256, dtype=torch.float16, device=dev)
    p = torch.zeros(2048, dtype=torch.int32, device=dev)
    q = torch.empty(1, 2, 256, dtype=torch.float16, device=dev)
    with pytest.raises(RuntimeError, match="linear 512-wide"):
        ext.qkv_prep(x, 1, 2, 256, 1, w, w, inv, one, one, q, _tab(ring), _tab(ring), _tab(p), 2048, 1e-6, 8)
