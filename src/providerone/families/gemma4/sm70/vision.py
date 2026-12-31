"""Gemma 4 image/video input on the eight-V100 TP8/ETP4 provider: the tensor-parallel vision tower, prompt-cache ids
and prompt chunk bounds for visual blocks.

The CPU processor, prepared media (``PreparedGemmaVision``: expanded placeholders, one block per image or video
frame) and the tower's arithmetic graph are the single-GPU provider's (``..cuda.vision``: ``GemmaVisionProcessor``,
``GemmaCudaVision._tower``). This module adds what eight ranks need:

Placement: TP8 over the lane's ranks, every rank in step. Rank r holds attention heads 2r, 2r+1 (q/k/v output rows,
o_proj input columns) and MLP intermediate rows [538 r, 538 r + 538) (gate/up rows, down_proj columns); the o_proj and
down_proj partials are summed by the target's FP32 NCCL all-reduce (the prompt rows' own reduction), so every rank
ends each layer with the same residual. Norms, patch embedding, the position table rows a frame can address, pooling,
standardization and the projector are replicated, so every rank computes the same features for its prompt rows and
no feature broadcast is needed. Rank 0 broadcasts a frame's patch pixels (FP32) to the ranks. About 152 MiB per rank
(against 1.15 GiB for the whole tower on one rank, which would lower every rank's KV budget by that much: the budget
is the smallest rank's).

Precision: GEMM operands FP16 (cuBLAS tensor cores, FP32 accumulation and FP32 outputs: ``fp16_linear``); weights
BF16 -> FP16, checked at load (finite, exact in FP16's normal range, |error| <= 2**-25 on its subnormal grid: the
DeepSeek-V4.1 tower's rule). Residual stream, norms, RoPE, attention (FP32 SDPA), pooling, standardization and the
features are FP32. The reference (HF transformers, the single-GPU path) computes in BF16; FP16 operands keep three
more mantissa bits at every rounding point, so this tower is not less accurate unless an operand leaves FP16's range
(measured on CPU: task ledger). SM70 has no BF16 tensor cores.

Prompt-cache identity (``prefix_ids``): every visual block's positions carry ids >= the vocabulary derived from the
frame's processed pixels, kind, grid and soft-token count (sha256), so two prompts share a prefix only where their
media are the same pixels, never by placeholder ids alone; text-only prompts keep their ids (and persisted images).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..cuda.vision import GemmaCudaVision, PreparedGemmaVision, VisionFrame, validate_vision_config, vision_shapes

# Salt of the prompt-cache ids of visual blocks. Bump it whenever the features a block's KV is computed from would
# change for the same processed pixels (the tower's arithmetic or its weights' preparation, the injection into the
# residual stream, the attention masks of visual blocks): persisted and kept points of the old value never match.
MEDIA_KEY = b"providerone-gemma4-sm70-media-v1"


def fp16_linear(x, weight):
    """``x`` [..., K] (FP32) times FP16 ``weight`` [N, K]^T: FP16 operands, FP32 accumulation and output."""
    import torch

    shape = x.shape
    out = torch.mm(x.reshape(-1, shape[-1]).to(torch.float16), weight.t(), out_dtype=torch.float32)
    return out.view(*shape[:-1], weight.shape[0])


def _to_fp16(value, name: str):
    """BF16/FP32 CPU tensor -> FP16 under the load rule (module docstring)."""
    import torch

    wide = value.float()
    half = wide.half()
    if not bool(torch.isfinite(half).all()) or float((half.float() - wide).abs().max()) > 2.0 ** -25:
        raise ValueError(f"Gemma 4 vision tensor {name} does not fit FP16")
    return half


def position_rows(geometry) -> int:
    """Rows of each position-embedding axis a frame can address: the processor resizes a frame to at most
    ``image_patches`` (or ``video_patches``) patches on a grid whose sides are multiples of the pooling kernel
    (``vision._frame`` checks it), so a side is at most that many patches over one kernel side."""
    return max(geometry.image_patches, geometry.video_patches) // geometry.pooling_kernel_size


def shard_spans(raw: dict, rank: int, world: int) -> dict[str, tuple[int, int, int]]:
    """Per sharded tower matrix suffix: (axis, start, stop) of rank ``rank``'s part (whole heads, contiguous
    intermediate rows); every other tensor is replicated."""
    c = validate_vision_config(raw)
    heads, dim, inter = c["num_attention_heads"], c["head_dim"], c["intermediate_size"]
    if type(world) is not int or world < 1 or not 0 <= rank < world or heads % world or inter % world:
        raise ValueError(f"the Gemma 4 vision tower does not split over rank {rank} of {world}")
    width, part = heads // world * dim, inter // world
    attn, mlp = (rank * width, (rank + 1) * width), (rank * part, (rank + 1) * part)
    return {"self_attn.q_proj.linear.weight": (0, *attn), "self_attn.k_proj.linear.weight": (0, *attn),
            "self_attn.v_proj.linear.weight": (0, *attn), "self_attn.o_proj.linear.weight": (1, *attn),
            "mlp.gate_proj.linear.weight": (0, *mlp), "mlp.up_proj.linear.weight": (0, *mlp),
            "mlp.down_proj.linear.weight": (1, *mlp)}


def load_tower(get, raw: dict, geometry, rank: int, world: int, device) -> tuple[dict, Any]:
    """Rank ``rank``'s tower tensors and the projector from checkpoint reader ``get(name) -> CPU tensor`` (the
    validated headers: ``nvfp4_weights.validate_headers(..., vision=True)``). Matrices FP16 (``_to_fp16``), vectors
    and the position table FP32 (exact), the table cut to ``position_rows``. Keys are ``vision_shapes``' without the
    ``vision_tower.`` prefix."""
    c = validate_vision_config(raw)
    spans = shard_spans(raw, rank, world)
    rows = position_rows(geometry)
    if not 0 < rows <= c["position_embedding_size"]:
        raise ValueError("Gemma 4 vision position rows exceed the checkpoint's position table")
    tensors = {}
    for full in vision_shapes(raw):
        name = full.removeprefix("vision_tower.")
        value = get("model." + full)
        suffix = name.split(".", 3)[-1] if name.startswith("encoder.layers.") else None
        if suffix in spans:
            axis, start, stop = spans[suffix]
            value = value.narrow(axis, start, stop - start)
        if name == "patch_embedder.position_embedding_table":
            value = value[:, :rows].float()
        elif value.ndim == 2:
            value = _to_fp16(value, full)
        else:
            value = value.float()
        tensors[name] = value.contiguous().to(device)
    projector = _to_fp16(get("model.embed_vision.embedding_projection.weight"),
                         "embed_vision.embedding_projection.weight").contiguous().to(device)
    return tensors, projector


def frame_grid(frame: VisionFrame) -> tuple[int, int, int]:
    """(valid patches, grid width, grid height) of a validated frame (``vision._frame``: row-major grid, padding last)."""
    xy = frame.positions
    n = int((xy[:, 0] >= 0).sum())
    width, height = int(xy[:n, 0].max()) + 1, int(xy[:n, 1].max()) + 1
    if width * height != n:
        raise ValueError("Gemma 4 frame positions are not a row-major grid")
    return n, width, height


class TPGemmaVision(GemmaCudaVision):
    """Rank ``rank`` of ``world``'s part of the tower (module docstring). ``encode`` runs one frame (every rank in
    step: its all-reduces pair up) and returns the frame's features [soft tokens, text hidden] FP32, identical on every
    rank. On rank 0 the instance is also the server's vision frontend (``frontend``: the CPU processor; prepare,
    continued, video_size ... are ``GemmaCudaVision``'s). No cross-request state: features are the caller's."""

    unpadded_attention = True        # ``encode`` passes valid patch rows only (exact: padding keys are masked out)

    def __init__(self, raw: dict, tensors: dict, projector, *, rank: int, world: int, geometry, reduce=None,
                 frontend=None):
        import torch

        self.config = c = validate_vision_config(raw)
        spans = shard_spans(raw, rank, world)
        rows = position_rows(geometry)
        if world > 1 and reduce is None:
            raise ValueError("a tensor-parallel Gemma 4 vision tower needs the ranks' FP32 all-reduce")
        h, d = c["hidden_size"], c["head_dim"]
        expected = {}
        for full, shape in vision_shapes(raw).items():
            name = full.removeprefix("vision_tower.")
            suffix = name.split(".", 3)[-1] if name.startswith("encoder.layers.") else None
            if suffix in spans:
                axis, start, stop = spans[suffix]
                shape = tuple(stop - start if i == axis else n for i, n in enumerate(shape))
            if name == "patch_embedder.position_embedding_table":
                shape = (2, rows, h)
            expected[name] = (shape, torch.float16 if len(shape) == 2 else torch.float32)
        if set(tensors) != set(expected) or any(tuple(tensors[k].shape) != s or tensors[k].dtype != t
                                                for k, (s, t) in expected.items()):
            raise ValueError(f"Gemma 4 vision tensors are not rank {rank} of {world}'s (load_tower)")
        text = raw["text_config"]["hidden_size"]
        if tuple(projector.shape) != (text, h) or projector.dtype != torch.float16:
            raise ValueError("Gemma 4 vision projector must be FP16 [text hidden, vision hidden]")
        self.weights, self.frontend, self.raw_config = tensors, frontend, raw
        self.rank, self.world, self.reduce = rank, world, reduce
        self.geometry, self.rows = geometry, rows
        first = tensors["patch_embedder.input_proj.weight"]
        self.device, self.dtype = first.device, torch.float32
        self.projection = projector
        self.projector = lambda x: fp16_linear(x, self.projection)
        self.hidden_size = text
        self.image_token, self.video_token = raw["image_token_id"], raw["video_token_id"]
        self.media_tokens = frozenset((self.image_token, self.video_token))
        self.videos = True
        self.image_limits = None
        self.image_tokens = 4096
        self.inverse = 1 / (c["rope_parameters"]["rope_theta"] ** (
            torch.arange(0, d // 2, 2, dtype=torch.float32, device=self.device) / (d // 2)))

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.weights.values(), self.projection))

    def _linear(self, x, weight):
        return fp16_linear(x, weight)

    def _reduce(self, partial):
        if self.world > 1:
            self.reduce(partial)
        return partial

    def warm(self) -> None:
        raise RuntimeError("the TP8 Gemma 4 tower warms through the engine (every rank in step)")

    def encode(self, pixels, width: int, height: int):
        """Features [width * height / pool**2, text hidden] FP32 of one frame: ``pixels`` [width * height,
        3 * patch**2] FP32 on the tower's device, its valid patches in row-major grid order (no padding)."""
        import torch

        c, k = self.config, self.config["pooling_kernel_size"]
        n = width * height
        if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0 or width % k
                or height % k or max(width, height) > self.rows
                or tuple(pixels.shape) != (n, 3 * c["patch_size"] ** 2) or pixels.dtype != torch.float32):
            raise ValueError("Gemma 4 vision frame grid or pixels are outside the tower's prepared bounds")
        index = torch.arange(n, device=self.device)
        positions = torch.stack((index % width, index // width), dim=-1)[None]
        features = self._tower(pixels[None], positions)
        if tuple(features.shape) != (n // k ** 2, self.hidden_size):
            raise RuntimeError("Gemma 4 vision tower output does not match its frame")
        return features


def check_frame(frame: VisionFrame, rows: int) -> tuple[int, int, int]:
    """Rank 0, before a frame is announced: its grid fits the tower's position rows (else ValueError)."""
    n, width, height = frame_grid(frame)
    if max(width, height) > rows:
        raise ValueError("Gemma 4 vision frame grid exceeds the tower's position rows")
    return n, width, height


def frame_digest(frame: VisionFrame) -> bytes:
    """sha256 over ``MEDIA_KEY``, the frame's kind, soft-token count, grid and its valid processed pixels."""
    n, width, height = frame_grid(frame)
    digest = hashlib.sha256(MEDIA_KEY + b"\0" + frame.kind.encode() + b"\0")
    digest.update(np.asarray([frame.soft_tokens, width, height], dtype="<u8").tobytes())
    digest.update(memoryview(np.ascontiguousarray(frame.pixels[:n], dtype="<f4")).cast("B"))
    return digest.digest()


def prefix_ids(prepared: PreparedGemmaVision, vocab: int) -> tuple[int, ...]:
    """The prompt ids the prompt-prefix cache keys on (and the prompt forwards carry, ``_forward`` maps them back):
    every position of a visual block holds an id >= ``vocab``, word ``j % 8`` of its frame's ``frame_digest`` at block
    offset ``j``; ids outside blocks are the prompt's own. Equal ids up to a point mean equal media there."""
    room = (1 << 31) - 1 - vocab
    if room <= 0 or len(prepared.frames) != len(prepared.blocks):
        raise ValueError("Gemma 4 media cache ids need room above the vocabulary and one block per frame")
    ids = list(prepared.token_ids)
    for frame, (start, end) in zip(prepared.frames, prepared.blocks):
        if end - start != frame.soft_tokens:
            raise ValueError("Gemma 4 visual block length differs from its frame's soft tokens")
        digest = frame_digest(frame)
        words = [vocab + int.from_bytes(digest[4 * k:4 * k + 4], "little") % room for k in range(8)]
        ids[start:end] = (words * -(-(end - start) // 8))[:end - start]
    return tuple(ids)


def chunk_end(start: int, stop: int, blocks: Sequence[tuple[int, int]]) -> int:
    """A prompt chunk [start, stop) moved off the inside of any visual block (sliding attention is bidirectional
    inside a block, so every block lies wholly in one forward): it ends before a block it would cut, or, when it
    starts on that block, after it. ValueError when ``start`` is inside a block (no state is kept there)."""
    for begin, end in blocks:
        if begin < start < end:
            raise ValueError("a Gemma 4 prompt chunk starts inside a visual block")
        if begin < stop < end:
            return begin if begin > start else end
    return stop


def block_start(position: int, blocks: Sequence[tuple[int, int]]) -> int:
    """``position``, or the start of the visual block it lies inside (a kept chunk boundary moves there)."""
    for begin, end in blocks:
        if begin < position < end:
            return begin
    return position


def widest_grid(geometry) -> tuple[int, int]:
    """(width, height) in patches of the largest frame the processor makes: pooling-aligned sides, at most the image
    patch bound, the squarest such grid (the tower's cost bound: its attention is quadratic in patches)."""
    k, bound = geometry.pooling_kernel_size, max(geometry.image_patches, geometry.video_patches)
    best = (0, 0, 0)
    for height in range(k, bound // k + 1, k):
        width = bound // height // k * k
        if width:
            best = max(best, (width * height, -abs(width - height), width))
    area, _, width = best
    return width, area // width


def longest_block(geometry) -> int:
    return max(geometry.image_soft_tokens, geometry.video_soft_tokens)
