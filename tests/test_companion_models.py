"""The embedding model and the reranker, whole and split over eight ranks, against Transformers' own on tiny checkpoints."""

import json
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "EmbeddingGemma2Config"):
    pytest.skip("this Transformers has no EmbeddingGemma 2", allow_module_level=True)

from providerone.companions import arith, fused
from providerone.companions.arith import HeadSplit
from providerone.companions.embedding_gemma2 import EmbeddingGemma2
from providerone.companions.packed import Batch, Packing
from providerone.companions.qwen3_reranker import Qwen3Reranker
from providerone.companions.recorded import Recorded
from providerone.companions.worker import EMBED, IMAGE as PICTURE, RERANK, Companions

IMAGE, AUDIO = 90, 91


class Ranks:
    """``world`` ranks as threads whose cross-rank sum adds their FP32 parts in rank order."""

    def __init__(self, make, world):
        self.world, self.gate, self.parts = world, threading.Barrier(world), [None] * world
        self.models = [make(rank, world, self._reduce(rank) if world > 1 else None) for rank in range(world)]

    def _reduce(self, rank):
        def reduce(part, dtype):
            assert part.dtype == torch.float32
            self.parts[rank] = part.to(dtype)
            self.gate.wait()
            total = sum(self.parts[1:], self.parts[0].clone())      # rounded as NCCL rounds: after every part
            self.gate.wait()
            return total
        return reduce

    def __call__(self, work):
        out, errors = [None] * self.world, []

        def go(rank):
            try:
                with torch.inference_mode():
                    out[rank] = work(self.models[rank])
            except BaseException as error:
                errors.append(error)
                self.gate.abort()

        threads = [threading.Thread(target=go, args=(rank,)) for rank in range(self.world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
        assert all(torch.equal(out[0], other) for other in out[1:])
        return out[0]


def tokens(*lengths, top=80):
    return [np.random.default_rng(length + i).integers(3, top, length) for i, length in enumerate(lengths)]


def packed(rows, causal, length=None, bins=1, shared=0, media=()):
    """The rows as one batch, by default in one bin."""
    packing = Packing(length or sum(map(len, rows)), bins)
    assert all([packing.add(np.asarray(row), shared, rows) for row in rows])
    return Batch.of(packing.words(media), causal=causal)


def drive(part, state, step=1):
    for stop in range(step, part.layers + step, step):
        part.run(state, min(stop, part.layers))
    return part.finish(state)


@pytest.fixture(params=(torch.float32, torch.float16), ids=("exact", "served"))
def limit(request, monkeypatch):
    """The largest allowed difference: FP32 operands show the computation is the official one, FP16 operands are what is
    served, whose rounding these random weights amplify."""
    monkeypatch.setattr(arith, "OPERANDS", request.param)
    return 2e-6 if request.param == torch.float32 else 2e-2


def save(model, root, **config):
    """An FP16-exact checkpoint in the published files' names and types."""
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if value.is_floating_point() and value.ndim > 1:
                value.copy_((torch.randn(value.shape, generator=generator) * 0.05).to(torch.bfloat16))
    model.to(torch.bfloat16).save_pretrained(root)
    saved = json.loads((root / "config.json").read_text())
    (root / "config.json").write_text(json.dumps({**saved, **config}))
    # loaded again: rounding a live model to BF16 also rounds its scales and rotary frequencies
    return type(model).from_pretrained(root, dtype=torch.float32, attn_implementation="eager").eval()


@pytest.fixture(scope="module")
def reranker(tmp_path_factory):
    root = tmp_path_factory.mktemp("reranker")
    config = transformers.Qwen3Config(vocab_size=9800, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                                      num_attention_heads=16, num_key_value_heads=8, head_dim=8, tie_word_embeddings=True,
                                      max_position_embeddings=512, rope_theta=1000000.0, attn_implementation="sdpa")
    (root / "1_LogitScore").mkdir()
    (root / "1_LogitScore" / "config.json").write_text(json.dumps({"true_token_id": 9693, "false_token_id": 2152}))
    return root, save(transformers.Qwen3ForCausalLM(config), root, rope_theta=1000000)


@pytest.mark.parametrize("world", (1, 8))
def test_the_reranker_scores_as_the_official_model_does(reranker, world, limit):
    root, official = reranker
    ranks = Ranks(lambda rank, world, reduce: Qwen3Reranker(root, rank=rank, world=world, reduce=reduce), world)
    def official_scores(rows):
        with torch.inference_mode():
            return torch.stack([official(torch.tensor(row)[None]).logits[0, -1, [9693, 2152]].softmax(-1)[0] for row in rows])

    rows = tokens(40, 7, 23, 9, top=9800)
    # One bin, and bins with unused rows at their ends.
    for batch in (packed(rows, True), packed(rows, True, length=41, bins=3), packed(rows[1:2], True)):
        want = official_scores(rows if batch.spans.shape[1] > 1 else rows[1:2])
        assert torch.allclose(ranks(lambda model: drive(model, model.begin(batch))), want, atol=limit, rtol=0)

    head = tokens(12, top=9800)[0]
    rows = [np.concatenate([head, row]) for row in tokens(1, 30, 4, 17, top=9800)]
    for length, bins, used in ((200, 1, 12 + 52), (45, 2, 2 * 12 + 52)):         # the shared rows once a bin
        batch = packed(rows, True, length=length, bins=bins, shared=12)
        assert int((batch.table[4] > 0).sum()) == 52 and int((batch.table[2] > 0).sum()) == used
        got = ranks(lambda model: drive(model, model.begin(batch)))
        assert torch.allclose(got, official_scores(rows), atol=limit, rtol=0)


def test_a_long_input_is_computed_in_pieces(reranker, monkeypatch):
    root, _ = reranker
    monkeypatch.setattr(arith, "OPERANDS", torch.float32)
    batch, scores = packed(tokens(50, 31, top=9800), True, length=50, bins=2), []
    for rows, elements in ((8192, 32 << 20), (14, 400)):                    # whole; seven rows of each, steps of a few
        monkeypatch.setattr(arith, "PIECE_ROWS", rows)
        monkeypatch.setattr(arith, "SCORE_ELEMENTS", elements)
        ranks = Ranks(lambda rank, world, reduce: Qwen3Reranker(root, rank=rank, world=world, reduce=reduce), 8)
        scores.append(ranks(lambda model: drive(model, model.begin(batch))))
    assert torch.allclose(*scores, atol=2e-6, rtol=0)


@pytest.fixture(scope="module")
def embedder(tmp_path_factory):
    root = tmp_path_factory.mktemp("embedder")
    kinds = ["sliding_attention", "full_attention"] * 2
    text = dict(vocab_size=96, hidden_size=32, hidden_size_per_layer_input=16, intermediate_size=64, num_hidden_layers=4,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16, layer_types=kinds, sliding_window=9, embedding_dim=24,
                per_layer_config={"01": {"head_dim": 32, "num_key_value_heads": 1}, "03": {"head_dim": 32, "num_key_value_heads": 1}})
    vision = dict(hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=12, num_key_value_heads=12,
                  head_dim=8, global_head_dim=8, patch_size=4, pooling_kernel_size=3, position_embedding_size=64,
                  use_clipped_linears=False, standardize=False)
    audio = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=8, output_proj_dims=48, use_clipped_linears=True,
                 subsampling_conv_channels=[128, 4])
    config = transformers.EmbeddingGemma2Config(text_config=text, vision_config=vision, audio_config=audio,
                                                image_token_id=IMAGE, audio_token_id=AUDIO, video_token_id=92,
                                                boi_token_id=93, eoi_token_id=94, boa_token_id=89, eoa_token_index=88)
    model = save(transformers.AutoModel.from_config(config), root)
    (root / "1_Pooling").mkdir()
    (root / "1_Pooling" / "config.json").write_text(json.dumps({"embedding_dimension": 24, "pooling_mode": "mean",
                                                                "include_prompt": True}))
    return root, model


def official_vector(model, **inputs):
    with torch.inference_mode():
        out = model(**inputs).last_hidden_state
    mask = inputs["attention_mask"][..., None].float()
    return torch.nn.functional.normalize((out * mask).sum(1) / mask.sum(1), dim=-1)


@pytest.mark.parametrize("world", (1, 8))
def test_texts_images_and_sounds_embed_as_the_official_model_does(embedder, world, limit):
    root, official = embedder
    ranks = Ranks(lambda rank, world, reduce: EmbeddingGemma2(root, rank=rank, world=world, reduce=reduce), world)
    rows = tokens(50, 6, 31)
    want = torch.cat([official_vector(official, input_ids=torch.tensor(row)[None], attention_mask=torch.ones(1, len(row)))
                      for row in rows])
    for batch in (packed(rows, False), packed(rows, False, length=60, bins=2)):
        assert torch.allclose(ranks(lambda model: drive(model.text, model.text.begin(batch))), want, atol=limit, rtol=0)

    width, height, frames = 9, 6, 61
    generator = torch.Generator().manual_seed(3)
    pixels = torch.rand((width * height, 48), generator=generator)
    grid = torch.stack(torch.meshgrid(torch.arange(width), torch.arange(height), indexing="xy"), -1).view(-1, 2)
    mel = torch.randn((frames, 128), generator=generator)
    pictures, sounds = width * height // 9, ranks.models[0].audio.rows(frames)
    row = [2, 93, *[IMAGE] * pictures, 94, 40, 41, 89, *[AUDIO] * sounds, 88, 1]
    ids = torch.tensor([row])
    want = official_vector(official, input_ids=ids, attention_mask=torch.ones(1, len(row)), pixel_values=pixels[None],
                           image_position_ids=grid[None], input_features=mel[None],
                           input_features_mask=torch.ones(1, frames, dtype=torch.bool))

    def mixed(model):
        image = drive(model.image, model.image.begin(pixels, width, height))
        sound = drive(model.audio, model.audio.begin(mel))
        media = [(0, row.index(IMAGE), image), (0, row.index(AUDIO), sound)]
        return drive(model.text, model.text.begin(packed([row], False), media), step=3)

    assert torch.allclose(ranks(mixed), want, atol=limit, rtol=0)


@pytest.mark.parametrize("kind", ("embedding", "rerank"))
@pytest.mark.parametrize("world", (1, 8))
def test_a_recorded_pass_answers_as_the_model_does(embedder, reranker, kind, world, limit):
    """Fewer and shorter inputs than the recorded shape, one after the other: the unused rows hold what came before, also what
    another recording left in the input buffer they share."""
    if kind == "embedding":
        make = lambda rank, world, reduce: EmbeddingGemma2(embedder[0], rank=rank, world=world, reduce=reduce).text
    else:
        make = lambda rank, world, reduce: Qwen3Reranker(reranker[0], rank=rank, world=world, reduce=reduce)
    ranks = Ranks(make, world)

    def go(model):
        recorded, pairs = Recorded(model, 40, bins=2, parts=2), []
        small = Recorded(model, 24, beside=recorded)
        for lengths in ([30, 8, 25, 5], [7], [3, 20], [1, 1, 1]):
            for each in (recorded, small) if sum(lengths) <= 24 else (recorded,):
                batch = packed(tokens(*lengths), model.causal, each.length, each.bins)
                pairs += [drive(each, each.begin(batch)).clone(), drive(model, model.begin(batch))]
        for wrong in (packed(tokens(30, 30, 30), model.causal, 40, 3), packed(tokens(41), model.causal),
                      packed(tokens(20, 20), model.causal, 30, 2), packed(tokens(*[2] * 11), model.causal)):
            with pytest.raises(ValueError):
                recorded.begin(wrong)
        return torch.stack([torch.cat([row.flatten() for row in pairs[side::2]]) for side in (0, 1)])

    got, want = ranks(go)
    assert torch.isfinite(got).all() and torch.allclose(got, want, atol=limit, rtol=0)


@pytest.mark.parametrize("rank", (0, 1))
def test_no_length_needs_a_kernel_that_startup_did_not_build(embedder, reranker, monkeypatch, rank):
    """By Triton's own keys of its builds, without a GPU: a build while serving would hold up every reply."""
    triton = pytest.importorskip("triton")
    if fused.INTERPRET or triton.__version__ != "3.2.0":
        pytest.skip("Triton 3.2.0's launcher required")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import make_backend

    builds, backend = set(), make_backend(GPUTarget("cuda", 70, 32))

    class Launch:
        def __init__(self, name):
            self.name, self.kernel = name, getattr(fused, name)
            self.kernel.create_binder(backend)

        def __getitem__(self, grid):
            def launch(*args, **options):
                _, types, constants, _, extra = self.kernel.binder(*args, **options)
                builds.add((self.name, "".join(types), str((constants, extra))))
            return launch

    for name in ("_norm", "_heads", "_gated", "_weights", "_merge"):
        monkeypatch.setattr(fused, name, Launch(name))
    monkeypatch.setattr(fused, "compiled", lambda x: True)
    options = dict(rank=rank, world=8, reduce=lambda part, dtype: part)
    model, pairs = EmbeddingGemma2(embedder[0], **options), Qwen3Reranker(reranker[0], **options)
    own = object.__new__(Companions)
    own.device, own.parts = torch.device("cpu"), {EMBED: model.text, RERANK: pairs, PICTURE: model.image}

    def run(part, lengths):
        part.run(part.begin(packed(tokens(*lengths), part.causal, max(lengths), len(lengths))), part.layers)

    def image(width, height):
        model.image.run(model.image.begin(torch.zeros(width * height, 48), width, height), model.image.layers)

    with torch.inference_mode():
        own._build()
        run(model.text, [32])
        run(pairs, [32])
        image(12, 9)
        known = set(builds)
        for lengths in ([1], [2], [7], [33], [48], [100], [300], [512], [40, 33], [200, 7, 180], [16] * 17):
            run(model.text, lengths)
            run(pairs, lengths)
        for shape in ((3, 3), (6, 9), (21, 24)):
            image(*shape)
    assert len(known) > 20 and builds == known


@pytest.mark.parametrize("heads, world", ((4, 8), (12, 8), (16, 8), (8, 8), (4, 1)))
def test_every_head_and_row_part_has_one_rank(heads, world):
    splits = [HeadSplit.of(heads, heads, rank, world) for rank in range(world)]
    taken = [(split.heads[head], part) for split in splits for first, end, low, high in split.runs
             for head in range(first, end) for part in range(low, high)]
    assert sorted(taken) == [(head, part) for head in range(heads) for part in range(splits[0].parts)]
