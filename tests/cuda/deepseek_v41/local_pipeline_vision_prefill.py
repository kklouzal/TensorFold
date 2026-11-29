"""Private PP2 prefill of a single immutable, independently prepared vision span."""

from dataclasses import dataclass
from hashlib import sha256
import struct

import numpy as np
import torch

import local_pipeline_actual as actor
from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeRow
from tensorfold.families.deepseek_v4.cuda.target import BLOCK
from tensorfold.families.deepseek_v4.cuda.vision import (
    IMAGE_TOKEN_ID, MAX_TOKENS, OUT_DIM, PreparedVision, read_bias_vl,
)

_HEADER = struct.Struct("<8sIIIII32s32s32s")


@dataclass(frozen=True, slots=True)
class VisionPrefill:
    """One initial prompt, with its absolute visual interval and exact source receipts."""

    slot: int
    ids: tuple[int, ...]
    start: int
    end: int
    reply_tokens: int
    image_sha256: bytes
    span_sha256: bytes
    bias_sha256: bytes

    def __post_init__(self):
        if (type(self.slot) is not int or not 0 <= self.slot < 32 or type(self.ids) is not tuple
                or not 0 < len(self.ids) <= actor.PROMPT_ROWS or type(self.start) is not int or type(self.end) is not int
                or not 0 <= self.start < self.end <= len(self.ids) or self.end - self.start > MAX_TOKENS
                or type(self.reply_tokens) is not int or not 0 < self.reply_tokens <= actor.FULL_CONTEXT - len(self.ids)
                or any(type(value) is not bytes or len(value) != 32
                       for value in (self.image_sha256, self.span_sha256, self.bias_sha256))):
            raise ValueError("invalid private DeepSeek PP2 vision frame")
        if any(type(token) is not int or not 0 <= token < actor.VOCAB
               or (token == IMAGE_TOKEN_ID) != (self.start <= i < self.end) for i, token in enumerate(self.ids)):
            raise ValueError("DeepSeek PP2 needs exactly the prepared vision placeholder interval")

    @classmethod
    def from_prepared(cls, prepared, slot, reply_tokens, span_sha256, bias_sha256):
        if type(prepared) is not PreparedVision or len(prepared.frames) != 1 or len(prepared.blocks) != 1:
            raise ValueError("the private PP2 witness accepts one DeepSeek PreparedVision image")
        (start, end), = prepared.blocks
        image, = prepared.frames
        if end - start != image.tokens:
            raise ValueError("DeepSeek PP2 prepared image grid and span length disagree")
        return cls(slot, prepared.token_ids, start, end, reply_tokens, bytes.fromhex(image.content_hash),
                   span_sha256, bias_sha256)

    def wire(self):
        return (_HEADER.pack(b"DS41VIS1", self.slot, len(self.ids), self.start, self.end, self.reply_tokens,
                             self.image_sha256, self.span_sha256, self.bias_sha256)
                + struct.pack(f"<{len(self.ids)}I", *self.ids))


def execute(decoder, sequence, target, frame: VisionPrefill, *, span_bytes: bytes | None, bias_file):
    """Run one image prompt in a dedicated cold slot via the normal paired transport.

    The caller provides exclusive targets, their actual agreed model binding,
    stage-local page grants and the bounded PipelineDecode on all eight ranks.
    A canonical little-endian FP16 span from the independent oracle is offered
    only to input ranks. The output stage reconstructs just the image mask.
    """
    if type(frame) is not VisionPrefill or target.w.stage is None:
        raise ValueError("a prepared vision frame requires an owned DeepSeek PP2 stage")
    stage = target.w.stage
    pages = target.pool.owned.get(frame.slot)
    if (frame.slot >= target.slots - 1 or not pages or len(frame.ids) > target.max_tokens
            or len(frame.ids) + frame.reply_tokens > min(target.context, BLOCK * len(pages))):
        raise ValueError("DeepSeek PP2 vision prompt and reply exceed their shared grant")

    table, digest = read_bias_vl(bias_file)
    if bytes.fromhex(digest) != frame.bias_sha256:
        raise ValueError("DeepSeek PP2 vision routing bias differs from the agreed asset")
    features = None
    if stage.owns_input:
        count = frame.end - frame.start
        if (type(span_bytes) is not bytes or len(span_bytes) != count * OUT_DIM * 2
                or sha256(span_bytes).digest() != frame.span_sha256):
            raise ValueError("DeepSeek PP2 input vision span bytes differ from the agreed FP16 asset")
        span = np.frombuffer(span_bytes, dtype="<f2").astype(np.float16, copy=True).reshape(count, OUT_DIM)
        if not np.isfinite(span).all():
            raise ValueError("DeepSeek PP2 input vision span must be finite")
        features = torch.from_numpy(span)
    elif span_bytes is not None:
        raise ValueError("DeepSeek PP2 output stage must not retain image feature bytes")

    request = actor.Frame("vision-prefill", ((frame.slot, 0, len(frame.ids)),), frame.ids, ())
    vision_rows = tuple(range(frame.start, frame.end))
    rows = (DecodeRow(len(frame.ids) - 1, len(frame.ids)),)

    def compute(incoming, score_rows):
        # Tensor and KV view materialization starts only after the exact image
        # metadata and token frame have been admitted on all eight ranks.
        step = actor.step_for(target, request, [0] * target.slots)
        target.bias_vl = torch.from_numpy(table).to(target.device)
        if stage.owns_input:
            return target.forward_stage(step, vision_rows=vision_rows, vision_features=features.to(target.device))
        scores = torch.tensor(score_rows, dtype=torch.long, device=target.device)
        return target.forward_stage(step, scores, boundary=incoming, vision_rows=vision_rows)

    return decoder.execute(sequence, len(frame.ids), frame.wire(), rows, compute)
