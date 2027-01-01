"""DeepSeek-V4.1 vision host pieces: resize plan, placeholder expansion, preprocessing and the vision bias file."""

import hashlib
from array import array
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from providerone.families.deepseek_v4.cuda import vision as V

# (width, height) -> (n_vit_h, n_vit_w, n_llm_h, n_llm_w, tokens): upstream image_processor's plan on the friend's
# seven numerics images (ds41/vision-ref/numerics-cpu-20261031.log, plan_equal true against upstream)
KNOWN = {(1024, 701): (51, 74, 17, 25, 444), (450, 308): (33, 47, 11, 16, 189), (448, 448): (39, 39, 13, 13, 184),
         (1024, 640): (46, 74, 16, 25, 418), (300, 1400): (100, 22, 34, 8, 308), (2000, 260): (19, 143, 7, 48, 345),
         (1400, 1400): (93, 93, 31, 31, 994)}


@pytest.mark.parametrize("size", sorted(KNOWN))
def test_plan_matches_upstream_known_answers(size):
    n_llm_h, n_llm_w, best_h, best_w = V.plan_image_grid(*size)
    assert (best_h // V.PATCH, best_w // V.PATCH, n_llm_h, n_llm_w, V.num_image_tokens(n_llm_h, n_llm_w)) == KNOWN[size]


@pytest.mark.parametrize("size", [(1, 1), (1, 5000), (5000, 1), (8192, 8192), (14, 14), (37, 1013)])
def test_plan_bounds_extreme_aspects(size):
    n_llm_h, n_llm_w, best_h, best_w = V.plan_image_grid(*size)
    assert V.num_image_tokens(n_llm_h, n_llm_w) <= V.MAX_TOKENS
    assert best_h % V.PATCH == 0 and best_w % V.PATCH == 0 and V.llm_grid(best_h, best_w) == (n_llm_h, n_llm_w)


def test_warmup_grid_covers_the_maximum_admitted_patch_count():
    from providerone.vision.images import ImageLimits

    side = ImageLimits().max_dimension
    widthwise = V.plan_image_grid(side, 1)
    heightwise = V.plan_image_grid(1, side)
    assert (widthwise[2] // V.PATCH, widthwise[3] // V.PATCH) == V.MAX_PATCH_GRID == (3, 3063)
    assert (heightwise[2] // V.PATCH, heightwise[3] // V.PATCH) == (1533, 3)
    assert V.num_image_tokens(*widthwise[:2]) == V.num_image_tokens(*heightwise[:2]) == V.MAX_TOKENS


def _frame(n_vit_h, n_vit_w, tag):
    patches = np.zeros((n_vit_h * n_vit_w, 3, V.PATCH, V.PATCH), np.uint8)
    return V.ImageFrame(patches, n_vit_h, n_vit_w, tag)


def test_expand_placeholders_spans_and_continuation():
    a, b = _frame(6, 9, "a"), _frame(3, 3, "b")           # 2 x 3 grid -> 10 tokens; 1 x 1 -> 4 tokens
    assert (a.tokens, b.tokens) == (10, 4)
    prepared = V.expand_placeholders([5, V.IMAGE_TOKEN_ID, 7, V.IMAGE_TOKEN_ID, 8], [a, b])
    assert prepared.blocks == ((1, 11), (12, 16))
    assert prepared.token_ids == (5,) + (V.IMAGE_TOKEN_ID,) * 10 + (7,) + (V.IMAGE_TOKEN_ID,) * 4 + (8,)
    assert prepared.image_hashes == ("a", "b")
    longer = prepared.continued(prepared.token_ids + (9, 10))
    assert longer.blocks == prepared.blocks and longer.token_ids[-2:] == (9, 10)
    with pytest.raises(ValueError):
        prepared.continued(prepared.token_ids + (V.IMAGE_TOKEN_ID,))
    with pytest.raises(ValueError):
        prepared.continued((1,) + prepared.token_ids)
    with pytest.raises(ValueError):
        V.expand_placeholders([V.IMAGE_TOKEN_ID], [a, b])
    with pytest.raises(ValueError):
        V.expand_placeholders([1, 2], [a])


def test_config_contract():
    raw = {"image_token_id": V.IMAGE_TOKEN_ID, "vision_config": dict(V._VISION_CONFIG, rope_theta=10000)}
    V.check_config(raw)
    with pytest.raises(ValueError):
        V.check_config(dict(raw, image_token_id=1))
    with pytest.raises(ValueError):
        V.check_config(dict(raw, vision_config=dict(raw["vision_config"], downsample_ratio=2)))
    with pytest.raises(ValueError):
        V.check_config(dict(raw, vision_config=dict(raw["vision_config"], max_wh_ratio=4)))


def test_bias_file(tmp_path):
    table = np.arange(40 * 384, dtype="<f4").reshape(40, 384) / 1000
    path = tmp_path / "b.f32"
    path.write_bytes(table.tobytes())
    got, digest = V.read_bias_vl(path)
    assert np.array_equal(got, table) and digest == hashlib.sha256(table.tobytes()).hexdigest()
    path.write_bytes(table.tobytes()[:-4])
    with pytest.raises(ValueError):
        V.read_bias_vl(path)
    bad = table.copy()
    bad[3, 7] = np.nan
    path.write_bytes(bad.tobytes())
    with pytest.raises(ValueError):
        V.read_bias_vl(path)


def test_preprocess_pads_grey_and_patchifies():
    pytest.importorskip("PIL")
    from providerone.vision.images import ImageInput

    w, h = 700, 500
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = np.arange(w, dtype=np.uint16)[None, :] % 251
    rgb[..., 1] = (np.arange(h, dtype=np.uint16)[:, None] * 3) % 253
    frame = V.preprocess(ImageInput(w, h, rgb.tobytes()))
    n_llm_h, n_llm_w, best_h, best_w = V.plan_image_grid(w, h)
    assert (frame.n_vit_h * V.PATCH, frame.n_vit_w * V.PATCH) == (best_h, best_w)
    assert (frame.n_llm_h, frame.n_llm_w) == (n_llm_h, n_llm_w) and not frame.patches.flags.writeable
    # unpatchify = the padded image; ImageOps.pad centres the resized image on grey 127
    image = frame.patches.reshape(frame.n_vit_h, frame.n_vit_w, 3, V.PATCH, V.PATCH).transpose(2, 0, 3, 1, 4)
    image = image.reshape(3, best_h, best_w)
    from PIL import Image, ImageOps
    expected = np.asarray(ImageOps.pad(Image.fromarray(rgb), (best_w, best_h), color=V.PAD_COLOR)).transpose(2, 0, 1)
    assert np.array_equal(image, expected)


def _known(images):
    """``iter_known_images``' pairs of images decoded for this request, each from its own source."""
    from providerone.vision.images import ImageSource, KnownImage

    for i, image in enumerate(images):
        yield ImageSource(f"data:{i}"), KnownImage(image, 1, 1, 1)


def test_prepare_expands_five_images_at_the_exact_context_budget():
    pytest.importorskip("PIL")
    from providerone.vision.images import ImageInput

    frontend = V.Frontend(context_window=1 << 20)
    prompt = [5, *([V.IMAGE_TOKEN_ID] * 5), 8]
    frontend.template = SimpleNamespace(encode=lambda _tokenizer, _rendered, segments, compact: array("i", prompt))
    frontend.tokenizer = frontend.segments = None
    images = [ImageInput(1, 1, bytes((index, 0, 0))) for index in range(5)]
    prepared = frontend.prepare_image_stream("rendered", _known(images), len(images), max_prompt_tokens=922)
    assert prepared.token_ids == (5,) + (V.IMAGE_TOKEN_ID,) * 920 + (8,)
    assert prepared.image_hashes == tuple(image.content_hash for image in images)
    assert all(frame.pixels is image for frame, image in zip(prepared.frames, images, strict=True))


def test_large_vision_prompt_retains_smaller_inputs_and_preserves_patch_pixels(monkeypatch):
    pytest.importorskip("PIL")
    from providerone.vision.images import ImageInput

    frontend = V.Frontend(context_window=1 << 20)
    prompt = [5, *([V.IMAGE_TOKEN_ID] * 5), 8]
    frontend.template = SimpleNamespace(encode=lambda _tokenizer, _rendered, segments, compact: array("i", prompt))
    frontend.tokenizer = frontend.segments = None
    strip = ImageInput(8192, 1, bytes((12, 34, 56)) * 8192)
    square = ImageInput(1400, 1400, bytes((1, 2, 3)) * (1400 * 1400))
    eager_strip = V.preprocess(strip)
    image_calls = []
    patch_pixels = V._patch_pixels

    def record(image, *geometry):
        image_calls.append(image.content_hash)
        return patch_pixels(image, *geometry)

    monkeypatch.setattr(V, "_patch_pixels", record)
    prepared = frontend.prepare_image_stream("rendered", _known([strip] * 4 + [square]), 5, max_prompt_tokens=5100)
    assert len(prepared.token_ids) == 5092
    assert image_calls == [square.content_hash]
    for frame in prepared.frames[:4]:
        assert frame.pixels is strip and frame.tokens == 1024
    square_patches = prepared.frames[-1].pixels
    assert isinstance(square_patches, np.ndarray)
    assert square_patches.nbytes < len(square.pixels)

    # A scheduler turn estimates the deferred frame from its geometry. The
    # stand-in engine submits a tower command without materializing any pixels.
    decoder = _decoder(streams=3)
    stream = SimpleNamespace(vision=prepared, encoded={}, encoding=None, background=False)
    assert not decoder._encode(stream, *prepared.blocks[0])
    assert image_calls == [square.content_hash]
    materialized = V.pinned_patches(prepared.frames[0], pin=False).numpy()
    assert image_calls == [square.content_hash, strip.content_hash]
    assert np.array_equal(materialized, eager_strip.patches)


def test_shared_window_counts_expanded_media_text_and_reply_together(tmp_path):
    from providerone.server.errors import ContextLengthError
    from tests.test_vision_server import cuda_app, image_messages

    frontend = V.Frontend(context_window=1 << 20)
    prompt = [5, *([V.IMAGE_TOKEN_ID] * 23), 8]
    frontend.template = SimpleNamespace(encode=lambda _tokenizer, _rendered, segments, compact: array("i", prompt))
    frontend.tokenizer = frontend.segments = None
    app = cuda_app(frontend, tmp_path)
    app.context_window = app.engine.context_window = 4237
    frontend.context_window = 4237
    body = {"messages": image_messages() * 23, "max_tokens": 3}
    prepared = app.prepare(body, True)
    assert len(prepared.prompt) == 4234 and prepared.max_tokens == 3
    assert len(prepared.vision.frames) == 23
    with pytest.raises(ContextLengthError, match="4234 tokens.*4 reply tokens"):
        app.prepare(dict(body, max_tokens=4), True)
    app.context_window = app.engine.context_window = 4233
    with pytest.raises(ContextLengthError, match="expanded image prompt"):
        app.prepare(body, True)


def _span(frame):
    """The stand-in tower's span of ``frame``: row j is (frame tag, j)."""
    import torch
    tag = float(ord(frame.content_hash))
    return torch.arange(frame.tokens, dtype=torch.float16)[:, None].expand(-1, V.OUT_DIM) + 1000 * tag


class _Engine:
    """The Decoder's tower operations (``DS41Engine.tower_*``) on a stand-in tower; records each group of blocks
    and the live handles (what every rank would hold)."""

    def __init__(self, block_ms):
        self.tower_block_ms, self.tower_patches, self.image_features = block_ms, 54, None
        self.groups, self.states, self.spans, self.next = [], {}, {}, 0

    def tower_begin(self, frame):
        handle, self.next = self.next, self.next + 1
        self.states[handle] = [frame, 0]
        return handle

    def tower_run(self, handle, stop):
        st = self.states[handle]
        self.groups.append((st[0].content_hash, st[1], stop))
        st[1] = max(st[1], stop)
        return self.groups[-1]                               # stands for the group's end event

    def tower_span(self, handle):
        frame, done = self.states.pop(handle)
        assert done == V.LAYERS
        self.spans[handle] = _span(frame)

    def tower_stage(self, pieces):
        import torch
        rows = []
        for h, first, end, release in pieces:
            rows.append(self.spans[h][first:end])
            if release:
                del self.spans[h]
        self.image_features = torch.cat(rows)

    def tower_free(self, handles):
        for h in handles:
            self.states.pop(h, None)
            self.spans.pop(h, None)


def _decoder(streams=0, block_ms=40.0):
    from collections import deque
    from types import SimpleNamespace

    from providerone.families.deepseek_v4.cuda.engine import Decoder
    from providerone.families.deepseek_v4.cuda.schedule import GROUPS_AHEAD, PromptTurns
    d = object.__new__(Decoder)
    d.e = _Engine(block_ms)
    d.streams = {i: SimpleNamespace(background=False, done=False, waiting=False) for i in range(streams)}
    d.filling, d.groups, d.turns, d.launched = [], deque(maxlen=GROUPS_AHEAD), PromptTurns(lambda: 0.0), []
    d.turns.ran = lambda s, ms, filling, streams: d.launched.append(ms)
    d.GAP_MS = 175.0
    d.rounds = SimpleNamespace(estimate=lambda bucket: 25.0)
    d._bucket = lambda count: count
    return d


def test_decoder_encodes_frames_in_groups_and_feeds_each_chunk_its_rows():
    import torch
    a, b = _frame(6, 9, "a"), _frame(3, 3, "b")            # 10 and 4 tokens
    prepared = V.expand_placeholders([5, V.IMAGE_TOKEN_ID, 7, V.IMAGE_TOKEN_ID, 8], [a, b])   # spans [1,11) [12,16)
    s = type("S", (), {"background": False})()
    s.vision, s.encoded, s.encoding = prepared, {}, None

    def encode(d, start, stop):
        """The rounds chunk [start, stop) waited: each launched one group, counted and bounded as a prompt group."""
        rounds, before = 0, len(d.e.groups)
        while not d._encode(s, start, stop):
            rounds += 1
            assert d.groups[-1] == d.e.groups[-1] and d.grouped
        assert rounds == len(d.e.groups) - before
        return rounds

    d = _decoder()
    assert encode(d, 0, 6) == 16                            # nothing decoding: GROUP_MS (80), two 40 ms blocks each
    assert d.e.groups == [("a", at, at + 2) for at in range(0, V.LAYERS, 2)] and d.launched == [80.0] * 16
    span_a, span_b = _span(a), _span(b)
    assert torch.equal(d.e.image_features, span_a[0:5]) and set(s.encoded) == {0}   # a straddles into the next chunk
    assert set(d.e.spans) == {s.encoded[0]}
    assert encode(d, 6, 17) == 3                            # frame b alone (a sixth of the patches: 12 blocks a group)
    assert torch.equal(d.e.image_features, torch.cat([span_a[5:10], span_b]))
    assert s.encoded == {} and [g[0] for g in d.e.groups] == ["a"] * 16 + ["b"] * 3      # frame a was encoded once
    assert not d.e.spans and not d.e.states                 # every rank's spans released after their last chunk
    d.e.image_features = None
    assert d._encode(s, 16, 18) and d.e.image_features is None   # a text-only chunk stages nothing
    # streams decoding: groups of floor(gap target / per-block estimate) blocks
    from providerone.cuda.geometry import group_target
    d = _decoder(streams=3)
    s.encoded, s.encoding = {}, None
    encode(d, 0, 17)
    per = max(1, int(group_target(175.0, 25.0) // 40.0))
    groups = [g for g in d.e.groups if g[0] == "a"]
    assert all(stop - start <= per for _, start, stop in groups) and groups[-1][2] == V.LAYERS
    assert torch.equal(d.e.image_features, torch.cat([span_a, span_b]))
    assert not d.e.spans and not d.e.states
    # a background prompt's groups beside foreground streams: BACKGROUND_GROUP_MS (40), one block
    d, s.background = _decoder(streams=3), True
    s.encoded, s.encoding = {}, None
    assert encode(d, 0, 6) == V.LAYERS and d.launched == [40.0] * V.LAYERS


def test_decoder_cancel_releases_paused_and_unstaged_encodes():
    d = _decoder(streams=3)
    s = type("S", (), {"background": False})()
    a, b = _frame(6, 9, "a"), _frame(3, 3, "b")
    s.vision = V.expand_placeholders([V.IMAGE_TOKEN_ID, 7, V.IMAGE_TOKEN_ID], [a, b])
    s.encoded, s.encoding = {}, None
    while s.encoding is None or not s.encoded:              # frame a finished, frame b part-encoded
        assert not d._encode(s, 0, len(s.vision.token_ids))
    assert d.e.states and d.e.spans
    d.filling, d.paused, d.finishing = [s], {}, None
    assert d.cancel([s]) == [s]
    assert s.done and not d.filling
    assert not d.e.states and not d.e.spans and s.encoded == {} and s.encoding is None


def test_failed_vision_cancel_preserves_requests_for_drop():
    from types import SimpleNamespace

    d = _decoder()
    first = SimpleNamespace(vision=object(), encoded={0: 10}, encoding=None, done=False)
    second = SimpleNamespace(vision=object(), encoded={}, encoding=(0, 11, 2), done=False)
    d.paused, d.finishing = {}, None
    d.filling = [first, second]
    failure = RuntimeError("follower closed the control pipe")

    def free(handles):
        if handles == [11]:
            raise failure

    d.e.tower_free = free
    with pytest.raises(RuntimeError, match="follower closed"):
        d.cancel([first, second])
    assert not first.done and not second.done
    assert second.encoding == (0, 11, 2)
    d._broken = failure
    assert d.drop() == [first, second]


def test_engine_reuses_a_retired_tower_handle(monkeypatch):
    from types import SimpleNamespace

    from providerone.families.deepseek_v4.cuda import engine

    e = object.__new__(engine.DS41Engine)
    e.tower_states, e.tower_spans = {0: object()}, {1: object()}
    sent = []
    e.pipes = SimpleNamespace(send=sent.append)
    monkeypatch.setattr(V, "pinned_patches", lambda frame: object())

    def begin(kind, handle, height, width, ids, pixels):
        assert kind == engine.T_BEGIN
        assert handle not in e.tower_states and handle not in e.tower_spans
        e.tower_states[handle] = (height, width, pixels)

    e._tower = begin
    frame = _frame(3, 3, "a")
    assert e.tower_begin(frame) == 2
    del e.tower_spans[1]
    assert e.tower_begin(frame) == 1
    assert [engine._HEAD.unpack(packet)[2] for packet in sent] == [2, 1]


def _random_tower(gen, layers):
    """Full-size mmproj tensors (torch order, FP32) with ``layers`` blocks, the read_mmproj names."""
    import torch

    def r(*shape, scale=0.02):
        return torch.randn(*shape, generator=gen) * scale

    t = {"v.patch_embd.weight": r(V.DIM, 3, V.PATCH, V.PATCH), "v.patch_embd.bias": r(V.DIM),
         "v.post_ln.weight": 1 + r(V.DIM), "mm.1.weight": r(V.OUT_DIM, V.DIM * 9), "mm.1.bias": r(V.OUT_DIM),
         "mm.2.weight": r(V.OUT_DIM, V.OUT_DIM), "mm.2.bias": r(V.OUT_DIM), "v.token_embd.img_start": r(V.OUT_DIM),
         "v.token_embd.img_end": r(V.OUT_DIM), "v.image_newline": r(V.OUT_DIM)}
    for i in range(layers):
        p = f"v.blk.{i}."
        t.update({p + "attn_qkv.weight": r(3 * V.DIM, V.DIM, scale=0.05), p + "attn_qkv.bias": r(3 * V.DIM),
                  p + "attn_out.weight": r(V.DIM, V.DIM), p + "attn_out.bias": r(V.DIM),
                  p + "ffn_gate.weight": r(V.INTER, V.DIM), p + "ffn_up.weight": r(V.INTER, V.DIM),
                  p + "ffn_down.weight": r(V.DIM, V.INTER), p + "ln1.weight": 1 + r(V.DIM),
                  p + "ln2.weight": 1 + r(V.DIM)})
    return t


def test_take_shard_partitions_megatron_parts():
    import torch
    full = torch.arange(3 * 16 * 2, dtype=torch.float32).reshape(48, 2)       # q | k | v of 16 rows each
    parts = [V.take_shard(full, "v.blk.0.attn_qkv.weight", r, 8) for r in range(8)]
    assert all(p.shape == (6, 2) for p in parts)
    assert torch.equal(parts[3], torch.cat([full[6:8], full[22:24], full[38:40]]))
    matrix = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    for name in ("v.blk.0.attn_out.weight", "v.blk.0.ffn_down.weight", "mm.2.weight"):
        parts = [V.take_shard(matrix, name, r, 8) for r in range(8)]
        assert all(part.shape == (2, 4) for part in parts)
        assert torch.equal(torch.cat(parts), matrix)
    rows = torch.arange(16, dtype=torch.float32)
    assert torch.equal(torch.cat([V.take_shard(rows, "mm.1.bias", r, 8) for r in range(8)]), rows)
    for name in ("v.blk.0.attn_out.bias", "mm.2.bias"):
        assert torch.equal(V.take_shard(rows, name, 3, 8), rows[6:8])
    assert V.take_shard(full, "v.blk.0.attn_qkv.weight", 0, 1) is full
    with pytest.raises(ValueError):
        V.take_shard(torch.zeros(10, 3), "mm.1.weight", 0, 8)


def test_tp8_tower_equals_the_whole_tower(monkeypatch):
    """Eight simulated ranks gather features in rank order and reproduce the one-device FP32 span."""
    import threading

    import torch
    monkeypatch.setattr(V, "LAYERS", 2)
    # the CPU has no memory-efficient SDPA kernel: the math backend for both arms
    monkeypatch.setattr(V.VisionTower, "_attention",
                        lambda self, q, k, v: torch.nn.functional.scaled_dot_product_attention(
                            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))[0])
    full = _random_tower(torch.Generator().manual_seed(7), 2)
    gen = torch.Generator().manual_seed(3)
    frame = V.ImageFrame(torch.randint(0, 256, (7 * 8, 3, V.PATCH, V.PATCH), generator=gen,
                                       dtype=torch.uint8).numpy(), 7, 8, "x")
    one = V.VisionTower(full, "cpu", compute=torch.float32)
    whole = one.encode(frame, torch.float32)
    world = 8
    barrier, parts = threading.Barrier(world), [None] * world

    class Coll:
        def __init__(self, rank):
            self.rank = rank

        def gather(self, partial):
            parts[self.rank] = partial
            barrier.wait()
            gathered = torch.cat(parts, dim=-1)
            barrier.wait()
            return gathered

    towers = [V.VisionTower({n: V.take_shard(t, n, r, world) for n, t in full.items()}, "cpu",
                            compute=torch.float32, rank=r, world=world, comm=Coll(r)) for r in range(world)]
    assert all(t.nbytes() < 1.05 * one.nbytes() / world for t in towers)     # replicated parts are small
    out, errors = [None] * world, []

    def run(r):
        try:
            out[r] = towers[r].encode(frame, torch.float32)
        except BaseException as error:          # noqa: BLE001 - reported below
            errors.append(error)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert all(torch.equal(o, out[0]) for o in out)
    assert out[0].shape == (frame.tokens, V.OUT_DIM)
    rel = float((out[0] - whole).norm() / whole.norm())
    assert rel < 1e-5, rel
    assert torch.equal(out[0][0], whole[0]) and torch.equal(out[0][-1], whole[-1])


def test_serve_admits_vision_for_deepseek_v41():
    from providerone.vision.config import validate_vision_config
    raw = {"model_type": "deepseek_v41", "image_token_id": V.IMAGE_TOKEN_ID,
           "vision_config": dict(V._VISION_CONFIG, rope_theta=10000)}
    assert validate_vision_config(raw, "deepseek_v41") is raw["vision_config"]
    with pytest.raises(ValueError):
        validate_vision_config(dict(raw, image_token_id=7), "deepseek_v41")


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP"])
def test_deepseek_ingest_resizes_and_charges_the_retained_pixels(format):
    from dataclasses import replace
    from io import BytesIO

    from PIL import Image
    from providerone.vision.images import ImageInputError, _decode

    limits = replace(V.Frontend.image_limits, max_dimension=64, max_pixels=2048, max_source_pixels=8192)
    data = BytesIO()
    image = Image.new("RGB", (128, 48), "red")
    exif = image.getexif()
    exif[274] = 6
    image.save(data, format=format, exif=exif)
    decoded, source = _decode(data.getvalue(), "auto", limits, 1536)
    assert (decoded.width, decoded.height, len(decoded.pixels), source) == (24, 64, 4608, 128 * 48)
    with pytest.raises(ImageInputError, match="full message history"):
        _decode(data.getvalue(), "auto", limits, 1535)
    with pytest.raises(ImageInputError, match="decoded pixel limit"):
        _decode(data.getvalue(), "auto", replace(limits, max_source_pixels=6143), 8192)


def test_deepseek_stream_admits_by_expanded_tokens_and_stops_before_decoding_the_tail():
    from providerone.vision.images import ImageInput

    frontend = V.Frontend(context_window=1 << 20)
    frontend.template = SimpleNamespace(encode=lambda _tokenizer, _prompt, segments, compact: array(
        "i", [5, *([V.IMAGE_TOKEN_ID] * 4)]))
    frontend.tokenizer = frontend.segments = None
    image = ImageInput(8, 8, bytes(8 * 8 * 3))
    span = V.preprocess(image).tokens

    def images():
        yield image
        yield image
        raise AssertionError("decoded an image after exceeding context")

    assert frontend.image_limits.max_total_pixels is None
    with pytest.raises(ValueError, match="context length"):
        frontend.prepare_image_stream("", _known(images()), 4, max_prompt_tokens=span + 1)

    prepared = frontend.prepare_image_stream("", _known([image] * 4), 4, max_prompt_tokens=4 * span + 1)
    assert len(prepared.token_ids) == 4 * span + 1
    assert all(frame.pixels is image for frame in prepared.frames)


def test_placeholder_expansion_and_prefix_ids_match_their_per_token_definitions():
    """Each placeholder becomes its frame's span and each span position its digest word ``j % 8``, whatever the
    placement (first, adjacent, last) or the id container."""
    from providerone.vision.images import ImageInput

    def expected(prompt, frames, vocab):
        tokens, keys, it = [], [], iter(frames)
        for t in prompt:
            if int(t) != V.IMAGE_TOKEN_ID:
                tokens.append(int(t))
                keys.append(int(t))
                continue
            frame = next(it)
            digest = hashlib.sha256(f"ds41-image-v1\0{frame.content_hash}\0{frame.n_vit_h}x{frame.n_vit_w}".encode()).digest()
            words = [vocab + int.from_bytes(digest[4 * k:4 * k + 4], "little") % ((1 << 31) - 1 - vocab) for k in range(8)]
            tokens.extend([V.IMAGE_TOKEN_ID] * frame.tokens)
            keys.extend(words[j % 8] for j in range(frame.tokens))
        return tokens, keys

    frames = [V.preprocess(ImageInput(w, h, bytes((w, h, 1)) * (w * h))) for w, h in ((8, 8), (40, 20), (20, 61))]
    I = V.IMAGE_TOKEN_ID
    for prompt in ([I, 5, I, I, 9], [3, I, 4, I, I], [I, I, I], (1, I, 2, I, 3, I, 4), np.array([I, 7, I, 8, I])):
        prepared = V.expand_placeholders(prompt, frames)
        tokens, keys = expected(prompt, frames, 1000)
        assert prepared.token_ids == tuple(tokens) and all(type(t) is int for t in prepared.token_ids)
        assert prepared.compact == array("i", tokens)
        assert V.prefix_ids(prepared, 1000) == array("i", keys) == V.prefix_ids(replace(prepared, compact=None), 1000)
        assert prepared.compact == array("i", tokens)          # keyed in a copy
        assert [prepared.token_ids[a:b] for a, b in prepared.blocks] == [(I,) * f.tokens for f in frames]
    with pytest.raises(ValueError, match="2 image placeholders for 3 images"):
        V.expand_placeholders([I, 1, I], frames)


def test_image_prompts_are_keyed_and_hashed_off_the_scheduler_thread_with_the_same_placements(monkeypatch):
    """``Decoder.prepare_prompt`` (the submitting thread) keys an image prompt and finds its hash, message points and
    header; admission then converts, hashes and scans nothing. Conversations with images place exactly as they did when
    admission keyed them into a list."""
    import random
    import threading

    from providerone.families.deepseek_v4.cuda import engine
    from providerone.families.deepseek_v4.cuda.prefix import PrefixOwner, chunk_end
    from providerone.families.gemma4.sm70 import prefix_host
    from providerone.families.qwen4_exp.cuda import prefix_index
    from tests.test_deepseek_v41_prefix import A, T, U, _Head, _host_owner

    monkeypatch.setattr(prefix_host, "_to_slab", lambda slab, offset, tensor: tensor)      # the ranks' copies
    vocab, main = 130000, threading.get_ident()

    def owner():
        o = _host_owner(mib=8)
        d = object.__new__(engine.Decoder)
        d.__dict__.update(o.__dict__, _broken=None)
        for slot in d.slots:
            slot.owner = d
        d.host_tier.owner = d
        d.e.vocab, header = vocab, lambda ids: len(ids) - 1 if ids[-1] == T else None
        d.rerendered = header
        return d

    def serve(o, vision, old):
        s = SimpleNamespace(sid=0, prompt=vision.token_ids, count=4, draft=True, vision=vision, publish=True,
                            probabilities=None)
        if old:
            s.prompt = V.prefix_ids(vision, vocab).tolist()
        else:
            made = threading.Thread(target=o.prepare_prompt, args=(s,))
            made.start()
            made.join()
            assert type(s.prompt) is array and s.keyed is s.prompt
        PrefixOwner.place(o, s, o._cap(len(s.prompt) + 4), True)
        cached, start = s.cached, s.pos
        o.filling.append(s)
        while start < len(s.prompt) and s.head is None:
            o.keep_before(s, start)
            start = chunk_end(s.bounds, start, len(s.prompt))
        o.filling.remove(s)
        if s.head is None:
            o.keep_end(s, _Head())
        s.out, s.error, s.done, s.fed = [5, 6, 7], None, True, len(s.prompt) + 2
        o.retain_finished([s])
        return cached, s.bounds, s.whole, s.message_points, s.header_point

    def state(o):
        return ([(list(k[0]), k[1].index, k[2]["pos"]) for k in o.kept], dict(o.prefix_counters),
                [(e["hid"], e["start"], [list(p[0]) for p in e["points"]]) for e in o.host_tier.entries], o.e.ops)

    # nothing on the scheduler thread turns tokens into arrays or hashes them
    real = prefix_index._int64, prefix_index._chain
    now, before = owner(), owner()
    clock = [100.0]
    for o in (now, before):
        o.prefix_index.clock = lambda: clock[0]
    rng = random.Random(5)
    frames = [_frame(3 * h, 3 * w, name) for h, w, name in ((2, 3, "a"), (5, 9, "b"), (12, 20, "c"), (12, 20, "d"))]
    chats = [([1, *(10 + i for i in range(300)), U], []) for _ in range(4)]
    resumed = 0
    for turn in range(60):
        clock[0] += rng.choice((1.0, 40.0))
        ids, images = chats[rng.randrange(4)]
        if len(ids) > 5000:
            del ids[302:], images[:]
        for _ in range(rng.randrange(3)):
            ids.append(V.IMAGE_TOKEN_ID)
            images.append(rng.choice(frames))
        ids += [*(rng.randrange(100, 120000) for _ in range(rng.randrange(5, 900))), A, T]
        vision = V.expand_placeholders(array("i", ids), images)

        def off_thread(real):
            def checked(*args):
                assert threading.get_ident() != main
                return real(*args)
            return checked
        with monkeypatch.context() as patch:
            patch.setattr(prefix_index, "_chain", off_thread(real[1]))
            patch.setattr(prefix_index, "PromptHash", type("Off", (prefix_index.PromptHash,), {
                "__init__": off_thread(prefix_index.PromptHash.__init__), "__slots__": ()}))
            patch.setattr(now, "keep_reply", lambda s: None)       # (a reply's own blocks are hashed when it ends)
            got = serve(now, vision, False)
        with monkeypatch.context() as patch:
            patch.setattr(before, "keep_reply", lambda s: None)
            want = serve(before, vision, True)
        assert got == want and state(now) == state(before), turn
        resumed += got[0] > 0
        ids += [5, 6, 7, U]
    assert resumed > 30 and now.host_tier.counters["spills"]
