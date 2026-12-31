"""Gemma 4 SM70 image/video input (families/gemma4/sm70/vision.py, engine.Decoder media paths): the TP8 tower
against the resident tower, media prompt-cache ids, visual-block chunking, the sliding attention rule against
HF Gemma 4's masks, and the Decoder's encode/forward/cancel protocol against a recording fake engine. No GPU."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_gemma_cuda_vision_contracts import configuration, patches

from providerone.cuda.geometry import UnitCosts
from providerone.cuda.streams import Stream
from providerone.families.gemma4.cuda.vision import (
    GemmaCudaVision,
    PreparedGemmaVision,
    ProcessorGeometry,
    VisionFrame,
    _frame,
)
from providerone.families.gemma4.sm70 import engine as E
from providerone.families.gemma4.sm70 import vision as V
from providerone.families.gemma4.sm70.ops import OP_FORWARD, OP_TOWER, T_ENCODE, T_FREE


def emulated_fp16_linear(x, weight):
    """CPU stand-in for ``fp16_linear`` (CUDA-only out_dtype mm): FP16 operands, FP32 accumulation and output."""
    shape = x.shape
    return (x.reshape(-1, shape[-1]).half().float() @ weight.float().t()).view(*shape[:-1], weight.shape[0])


def checkpoint(seed=11):
    """A tiny Gemma 4 vision checkpoint (``configuration``), its tensors rounded to BF16 as the published one."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    torch.manual_seed(seed)
    raw = configuration()
    raw["vision_config"]["num_attention_heads"] = raw["vision_config"]["num_key_value_heads"] = 4
    raw["vision_config"]["head_dim"] = 4
    reference = Gemma4VisionModel(Gemma4VisionConfig(**raw["vision_config"])).eval()
    with torch.no_grad():
        reference.std_bias.copy_(torch.linspace(-0.4, 0.3, 16))
        reference.std_scale.copy_(torch.linspace(0.5, 1.5, 16))
    tensors = {"model.vision_tower." + k: v.to(torch.bfloat16) for k, v in reference.state_dict().items()
               if "rotary" not in k}
    tensors["model.embed_vision.embedding_projection.weight"] = (torch.randn(24, 16) * 0.2).to(torch.bfloat16)
    return raw, tensors


GEOMETRY = ProcessorGeometry(8, 4, 2, 2)            # 32 image patches: position rows 16 of the table's 32


def towers(raw, tensors, world):
    """``world`` TP ranks whose all-reduce sums the ranks' partials in rank order (threads, one barrier pair)."""
    sums, barrier = {}, threading.Barrier(world)

    def reduce_for(rank):
        def reduce(t):
            sums[rank] = t.clone()
            barrier.wait()
            total = sums[0].clone()
            for r in range(1, world):
                total += sums[r]
            barrier.wait()
            t.copy_(total)
        return reduce

    out = []
    for rank in range(world):
        loaded, projector = V.load_tower(tensors.__getitem__, raw, GEOMETRY, rank, world, "cpu")
        out.append(V.TPGemmaVision(raw, loaded, projector, rank=rank, world=world, geometry=GEOMETRY,
                                   reduce=reduce_for(rank)))
    return out


def encode_all(ranks, pixels, width, height):
    results = [None] * len(ranks)

    def run(r):
        with torch.inference_mode():
            results[r] = ranks[r].encode(pixels, width, height)

    threads = [threading.Thread(target=run, args=(r,)) for r in range(len(ranks))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def test_tp_tower_equals_the_resident_tower_on_the_same_operand_precision(monkeypatch):
    """The TP tower (shards, unpadded frame, FP32 rank sums) is the resident tower's graph: on world 1 it equals the
    resident tower (padded frame, masked attention) with the same FP16-operand linears to FP32 rounding; on 2 and 4
    ranks every rank holds identical features, equal to world 1 up to the sum order."""
    monkeypatch.setattr(V, "fp16_linear", emulated_fp16_linear)
    raw, tensors = checkpoint()

    class Resident(GemmaCudaVision):
        def _linear(self, x, weight):
            return emulated_fp16_linear(x, weight)

    weights = {k.removeprefix("model."): v.float() for k, v in tensors.items() if k.startswith("model.vision_tower.")}
    projection = tensors["model.embed_vision.embedding_projection.weight"].float()
    resident = Resident(raw, weights, lambda x: emulated_fp16_linear(x, projection))
    p, xy = patches(width=4, height=2, padded=16)
    frame = _frame(p, xy, raw["vision_config"], "image")
    with torch.inference_mode():
        expected = resident._features(frame)
    pixels = torch.tensor(p[:8])
    one = encode_all(towers(raw, tensors, 1), pixels, 4, 2)[0]
    assert one.shape == (2, 24) and one.dtype == torch.float32
    torch.testing.assert_close(one, expected, rtol=1e-5, atol=1e-5)
    for world in (2, 4):
        results = encode_all(towers(raw, tensors, world), pixels, 4, 2)
        assert all(torch.equal(results[0], r) for r in results[1:])
        torch.testing.assert_close(results[0], one, rtol=1e-5, atol=1e-5)


def test_tower_shards_tile_the_checkpoint_and_load_checks_fp16_exactness():
    raw, tensors = checkpoint()
    parts = [V.load_tower(tensors.__getitem__, raw, GEOMETRY, r, 2, "cpu")[0] for r in range(2)]
    name = "encoder.layers.0.self_attn.q_proj.linear.weight"
    whole = tensors["model.vision_tower." + name].float()
    torch.testing.assert_close(torch.cat([p[name].float() for p in parts]), whole, rtol=0, atol=0)
    down = "encoder.layers.1.mlp.down_proj.linear.weight"
    torch.testing.assert_close(torch.cat([p[down].float() for p in parts], 1),
                               tensors["model.vision_tower." + down].float(), rtol=0, atol=0)
    table = parts[0]["patch_embedder.position_embedding_table"]
    assert table.dtype == torch.float32 and table.shape == (2, V.position_rows(GEOMETRY), 16)
    bad = dict(tensors)
    bad["model.embed_vision.embedding_projection.weight"] = torch.full((24, 16), 1e6)
    with pytest.raises(ValueError, match="does not fit FP16"):
        V.load_tower(bad.__getitem__, raw, GEOMETRY, 0, 2, "cpu")
    with pytest.raises(ValueError, match="does not split"):
        V.shard_spans(raw, 0, 3)
    loaded, projector = V.load_tower(tensors.__getitem__, raw, GEOMETRY, 0, 2, "cpu")
    with pytest.raises(ValueError, match="rank 0 of 1"):            # a half shard is not a whole tower
        V.TPGemmaVision(raw, loaded, projector, rank=0, world=1, geometry=GEOMETRY)
    with pytest.raises(ValueError, match="all-reduce"):
        V.TPGemmaVision(raw, loaded, projector, rank=0, world=2, geometry=GEOMETRY)


def test_frames_outside_the_prepared_grid_bound_are_refused(monkeypatch):
    monkeypatch.setattr(V, "fp16_linear", emulated_fp16_linear)
    raw, tensors = checkpoint()
    tower = towers(raw, tensors, 1)[0]
    rows = V.position_rows(GEOMETRY)
    with pytest.raises(ValueError, match="prepared bounds"):
        tower.encode(torch.zeros(2 * (rows + 2), 12), rows + 2, 2)
    with pytest.raises(ValueError, match="prepared bounds"):
        tower.encode(torch.zeros(6, 12), 3, 2)                    # not pooling-aligned
    xy = np.stack([np.arange(2 * (rows + 2)) % (rows + 2), np.arange(2 * (rows + 2)) // (rows + 2)], -1)
    wide = SimpleNamespace(positions=xy)
    with pytest.raises(ValueError, match="position rows"):
        V.check_frame(wide, rows)


def test_widest_grid_is_the_processor_bound():
    real = ProcessorGeometry(280, 70, 16, 3)
    width, height = V.widest_grid(real)
    assert width * height == 2520 and width % 3 == 0 and height % 3 == 0
    assert V.position_rows(real) == 840 and V.longest_block(real) == 280


def frame(seed, kind="image", soft=6):
    """A validated-looking frame: ``soft`` x 4 patches on a 2 x (2 * soft) grid."""
    n = soft * 4
    xy = np.stack([np.arange(n) % 2, np.arange(n) // 2], -1)
    pixels = np.random.default_rng(seed).random((n, 12), dtype=np.float32)
    return VisionFrame(pixels, xy, soft, kind)


def prepared(tokens, frames, blocks):
    return PreparedGemmaVision(tuple(tokens), tuple(frames), tuple(blocks), ("x",) * len(frames), ())


def test_prefix_ids_key_media_by_pixels_and_keep_text_ids():
    vocab = 100
    a, b = frame(1), frame(2)
    tokens = [1, 2, *[90] * 6, 3, *[90] * 6, 4]
    blocks = ((2, 8), (9, 15))
    first = V.prefix_ids(prepared(tokens, (a, a), blocks), vocab)
    again = V.prefix_ids(prepared(tokens, (frame(1), frame(1)), blocks), vocab)
    other = V.prefix_ids(prepared(tokens, (a, b), blocks), vocab)
    assert first == again                                       # same pixels: same ids (a cache hit)
    assert first[:9] == other[:9] and first[9:15] != other[9:15]    # a different second image diverges there
    assert first[2:8] == first[9:15]                            # the same image twice: the same block ids
    marked = [i for i, v in enumerate(first) if v >= vocab]
    assert marked == [*range(2, 8), *range(9, 15)] and max(first) < 1 << 31
    assert [first[i] for i in (0, 1, 8, 15)] == [1, 2, 3, 4]
    video = V.prefix_ids(prepared(tokens, (a, frame(1, "video")), blocks), vocab)
    assert video[9:15] != first[9:15]                          # the kind is part of the identity
    with pytest.raises(ValueError, match="block length"):
        V.prefix_ids(prepared(tokens, (a, a), ((2, 8), (9, 14))), vocab)


def test_chunks_never_cut_a_visual_block():
    blocks = ((900, 1180), (2040, 2110))
    assert V.chunk_end(0, 1024, blocks) == 900                 # ends before the block it would cut
    assert V.chunk_end(900, 1024, blocks) == 1180              # starts on it: ends after it
    assert V.chunk_end(1180, 2048, blocks) == 2040
    assert V.chunk_end(2040, 3072, blocks) == 3072
    assert V.chunk_end(0, 900, blocks) == 900
    with pytest.raises(ValueError, match="inside a visual block"):
        V.chunk_end(1000, 2048, blocks)
    assert [V.block_start(p, blocks) for p in (0, 900, 901, 1179, 1180, 2100)] == [0, 900, 900, 900, 1180, 2040]


def test_sliding_rule_with_block_bounds_equals_hf_gemma4_vision_masks():
    """The kernel's visibility rule (attn_split BLK: kp <= qhi[q] and kp > q - window; qhi from ``_visual``) equals
    HF Gemma 4's sliding mask AND(sliding window, OR(causal, same vision group)) over a prompt with two images and a
    video frame, and its full-attention layers stay causal (qhi is passed to sliding layers only)."""
    pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
    from transformers.masking_utils import blockwise_overlay, sliding_window_overlay
    from transformers.models.gemma4.modeling_gemma4 import get_block_sequence_ids_for_mask

    n, window = 64, 8
    blocks = ((5, 17), (20, 26), (40, 51))
    types = torch.zeros(1, n, dtype=torch.long)
    for k, (a, b) in enumerate(blocks):
        types[0, a:b] = 2 if k == 2 else 1
    groups = get_block_sequence_ids_for_mask(types, "cpu")
    blockwise, sliding = blockwise_overlay(groups), sliding_window_overlay(window)
    zero = torch.tensor(0)
    expected = torch.tensor([[bool(sliding(zero, zero, torch.tensor(q), torch.tensor(k)))
                              and (k <= q or bool(blockwise(zero, zero, torch.tensor(q), torch.tensor(k))))
                              for k in range(n)] for q in range(n)])
    engine = object.__new__(E.Gemma4SM70Engine)
    engine.vocab, engine.vision = 100, SimpleNamespace(image_token=90)
    engine.target = SimpleNamespace(device="cpu")
    features = {h: torch.zeros(b - a, 3) for h, (a, b) in enumerate(blocks)}
    engine.tower_spans = dict(features)
    ids = [7] * n
    pairs = []
    for h, (a, b) in enumerate(blocks):
        ids[a:b] = [100 + h] * (b - a)
        pairs += [h, a]
    mapped, (at, stacked, qhi) = engine._visual(0, n, ids + pairs, n)
    assert max(mapped) < 100 and not engine.tower_spans and stacked.shape == (29, 3)
    assert at.tolist() == [i for a, b in blocks for i in range(a, b)]
    actual = torch.tensor([[k <= int(qhi[q]) and k > q - window for k in range(n)] for q in range(n)])
    assert torch.equal(actual, expected)
    engine.tower_spans = dict(features)
    with pytest.raises(RuntimeError, match="media cache ids"):
        engine._visual(0, n, [7] * n + pairs, n)


# ------------------------------------------------------------------------------------------ Decoder protocol
L = 30
IMAGE = 90


class FakeEngine:
    prompt_rows, layer_count, head, vocab = 1024, L, None, 1000

    def __init__(self):
        self.ops, self.layer_marks, self.encoded, self.handles = [], None, [], 0
        self.vision = SimpleNamespace(image_token=IMAGE, video_token=91, rows=840)
        self.tower_ms = (2520, 30.0)

    def free_device_bytes(self):
        return 1 << 30

    def tower_encode(self, frame):
        self.handles += 1
        self.ops.append((OP_TOWER, T_ENCODE, self.handles))
        return self.handles

    def tower_free(self, handles):
        self.ops.append((OP_TOWER, T_FREE, tuple(handles)))

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        self.ops.append((op, a, b, c, d, tuple(ids)))
        if op == OP_FORWARD:
            return "logits"


def decoder():
    d = object.__new__(E.Decoder)
    d.e, d.streams, d.filling, d.split, d.finishing, d.timing, d.timed = FakeEngine(), {}, [], None, None, None, []
    d.device_free_min, d._broken = None, None
    d.prompt_costs, d.round_ms, d.eos = UnitCosts(1024, [0.001 * 1024] * L), 20.0, ()
    d.keep_before = lambda s, start: None
    d.points = lambda ids: [int(p) for p in np.flatnonzero(np.asarray(ids) == 5)]
    d.rerendered = None
    return d


def media_request(d, soft=280):
    """900 text tokens (a message start at 1000 falls inside the image), one image block [900, 900 + soft), text."""
    f = VisionFrame(np.zeros((soft * 9, 3), np.float32),
                    np.stack([np.arange(soft * 9) % 42, np.arange(soft * 9) // 42], -1), soft, "image")
    tokens = [1] * 900 + [IMAGE] * soft + [2] * 99 + [5]
    tokens[0] = 5
    s = Stream(tuple(tokens), 4, vision=prepared(tokens, (f,), ((900, 900 + soft),)))
    d.prepare_prompt(s)
    s.pos, s.head, s.slot, s.keep_end, s.forced, s.cached = 0, None, 3, False, None, 0
    s.encoded = {}
    return s


def test_prepare_prompt_keys_media_and_finds_points_from_the_prompt_tokens():
    d = decoder()
    s = media_request(d)
    assert s.token_ids[900] == IMAGE and len(s.prompt) == len(s.token_ids) == 1280
    assert [i for i, v in enumerate(s.prompt) if v >= d.e.vocab] == list(range(900, 1180))
    assert s.prompt[:900] == s.token_ids[:900] and s.prompt[1180:] == s.token_ids[1180:]
    assert s.message_points == [0, 1279] and s.prompt_hash is not None
    s.message_points = [0, 1000, 1279]                      # a boundary inside the block moves to its start
    assert d._stops(s) == [900]
    wrong = Stream((1, 2, 3), 4, vision=s.vision)
    with pytest.raises(ValueError, match="does not belong"):
        d.prepare_prompt(wrong)


def test_media_prompt_chunks_encode_then_carry_their_blocks():
    d = decoder()
    s = media_request(d)
    d.filling = [s]
    d._fill()                                               # [0, 900): text only
    assert d.e.ops[-1][:4] == (OP_FORWARD, 3, 0, 900) and not d.e.ops[-1][4] & E.F_VISION
    d._fill()                                               # the image's frame, then its whole block
    (enc, fwd) = d.e.ops[-2:]
    assert enc == (OP_TOWER, T_ENCODE, 1)
    assert fwd[:4] == (OP_FORWARD, 3, 900, 280) and fwd[4] & E.F_VISION
    assert fwd[5][-2:] == (1, 0) and fwd[5][:280] == s.prompt[900:1180] and s.encoded == {}
    d._fill()
    assert d.e.ops[-1][:4] == (OP_FORWARD, 3, 1180, 100) and not d.e.ops[-1][4] & E.F_VISION


def test_while_streams_decode_a_frame_group_runs_a_round_before_its_chunk_and_cancel_frees_it():
    d = decoder()
    s = media_request(d)
    d.filling, d.streams = [s], {0: object()}
    s.pos = 900
    assert d._fill() == [] and d.e.ops[-1] == (OP_TOWER, T_ENCODE, 1)
    assert s.encoded == {0: 1}
    assert d.cancel([s]) == [s]
    assert d.e.ops[-1] == (OP_TOWER, T_FREE, (1,)) and s.encoded == {}


def test_media_admission_refuses_scoring_and_requires_the_tower():
    d = decoder()
    s = media_request(d)
    s.probabilities = SimpleNamespace(add_prompt=None)
    with pytest.raises(ValueError, match="text prompts only"):
        E.Decoder.admit(d, s)
    d.e.vision = None
    t = Stream(tuple(s.token_ids), 4, vision=s.vision)
    with pytest.raises(ValueError, match="--vision"):
        d.prepare_prompt(t)


def test_serve_vision_options_reach_the_sm70_engine_and_set_sub_options_are_refused(monkeypatch, tmp_path):
    import argparse

    from providerone import families, serve_options
    from providerone.families import gemma4

    made = {}
    monkeypatch.setattr(families, "read_config", lambda _: {})
    monkeypatch.setattr(families, "quant_method", lambda _: "compressed-tensors")
    monkeypatch.setattr(E, "Gemma4SM70Engine", lambda *a, **k: made.update(k) or "engine")
    base = {"drafter": "", "rank": 0, "master": "", "master_port": 1, "no_drafts": True, "context": None}
    vision = serve_options.vision_options(argparse.Namespace(vision=True, vision_urls=False, vision_offload=False))
    assert gemma4._sm70_engine(tmp_path, **base, **vision) == "engine" and made["vision"] is True
    for flag, message in (("vision_urls", "--vision-urls"), ("vision_offload", "--vision-offload")):
        with pytest.raises(ValueError, match=message):
            gemma4._sm70_engine(tmp_path, **base, **{**vision, flag: True})
