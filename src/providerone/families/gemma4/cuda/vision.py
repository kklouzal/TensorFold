"""Native Gemma 4 vision, with CPU processor data and request-owned features.

The checkpoint owns resizing, patch order and placeholder expansion. The native
tower consumes those patches; it never loads checkpoint Python or converts the
floating-point vision tower to a different weight format. Language positions
remain ordinary sequential positions. ``blocks`` must remain whole during
prefill because sliding attention is bidirectional inside each visual block.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class ProcessorGeometry:
    image_soft_tokens: int
    video_soft_tokens: int
    patch_size: int
    pooling_kernel_size: int

    @property
    def image_patches(self) -> int:
        return self.image_soft_tokens * self.pooling_kernel_size**2

    @property
    def video_patches(self) -> int:
        return self.video_soft_tokens * self.pooling_kernel_size**2


def processor_geometry(model_dir: str | Path) -> ProcessorGeometry:
    """Resolve processor geometry without importing Torch or reading model weights.

    Missing component fields use the installed Transformers 5.17 Gemma4 class
    defaults. Explicit checkpoint fields always take precedence. The instantiated
    processor is checked against this preparation result by ``from_directory``.
    """
    from providerone.checkpoint_metadata import read_config, read_json

    c = validate_vision_config(read_config(model_dir))
    metadata = read_json(model_dir, "processor_config.json") or {}
    components = []
    for name, default in (("image_processor", 280), ("video_processor", 70)):
        options = metadata.get(name, {})
        if not isinstance(options, dict):
            raise ValueError(f"Gemma processor {name} metadata must be an object")
        patch, pool, count = (options.get("patch_size", 16), options.get("pooling_kernel_size", 3),
                              options.get("max_soft_tokens", default))
        if (type(patch) is not int or type(pool) is not int or type(count) is not int
                or patch != c["patch_size"] or pool != c["pooling_kernel_size"]
                or count not in (70, 140, 280, 560, 1120)):
            raise ValueError(f"Gemma processor {name} geometry is unsupported or differs from the tower")
        components.append(count)
    return ProcessorGeometry(*components, c["patch_size"], c["pooling_kernel_size"])


def validate_vision_config(raw: dict) -> dict:
    """Validate the native vision contract before loading any tensor payload."""
    config = raw.get("vision_config")
    if raw.get("model_type") != "gemma4" or not isinstance(config, dict):
        raise ValueError("Gemma CUDA vision requires a complete Gemma 4 vision checkpoint")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "patch_size", "pooling_kernel_size",
                "position_embedding_size"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"invalid Gemma vision configuration: {key}")
    h, heads, dim = (config[k] for k in ("hidden_size", "num_attention_heads", "head_dim"))
    if h != heads * dim or config["num_key_value_heads"] != heads or dim % 4:
        raise ValueError("Gemma vision requires equal query/key/value heads and axial head width divisible by four")
    rope = config.get("rope_parameters") or {}
    if (rope.get("rope_type", "default") not in ("default", "axial")
            or not isinstance(rope.get("rope_theta"), (int, float))
            or not math.isfinite(rope["rope_theta"]) or rope["rope_theta"] <= 0):
        raise ValueError("Gemma vision requires the checkpoint's static axial rotary frequencies")
    eps = config.get("rms_norm_eps")
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Gemma vision requires a finite positive RMS epsilon")
    if (config.get("hidden_activation") != "gelu_pytorch_tanh" or config.get("attention_bias", False)
            or config.get("use_clipped_linears", False) or config.get("attention_dropout", 0.0) != 0.0):
        raise ValueError("unsupported Gemma vision activation, biased/clipped linears or attention dropout")
    if type(raw.get("text_config", {}).get("hidden_size")) is not int or raw["text_config"]["hidden_size"] <= 0:
        raise ValueError("Gemma vision requires the language embedding width")
    for key in ("image_token_id", "video_token_id"):
        if type(raw.get(key)) is not int or raw[key] < 0:
            raise ValueError(f"Gemma vision requires a valid {key}")
    if raw["image_token_id"] == raw["video_token_id"]:
        raise ValueError("Gemma image and video token IDs must differ")
    return config


def vision_shapes(raw: dict) -> dict[str, tuple[int, ...]]:
    """The floating-point tower's exact tensor schema, separate from the projector."""
    c = validate_vision_config(raw)
    h, m, d = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    shapes = {"patch_embedder.input_proj.weight": (h, 3 * c["patch_size"]**2),
              "patch_embedder.position_embedding_table": (2, c["position_embedding_size"], h)}
    if c.get("standardize", False):
        shapes.update(std_bias=(h,), std_scale=(h,))
    for i in range(c["num_hidden_layers"]):
        base = f"encoder.layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                     "post_feedforward_layernorm"):
            shapes[base + name + ".weight"] = (h,)
        for name in ("q", "k", "v", "o"):
            shapes[base + f"self_attn.{name}_proj.linear.weight"] = (h, h)
        for name in ("q", "k"):
            shapes[base + f"self_attn.{name}_norm.weight"] = (d,)
        for name in ("gate", "up"):
            shapes[base + f"mlp.{name}_proj.linear.weight"] = (m, h)
        shapes[base + "mlp.down_proj.linear.weight"] = (h, m)
    return {"vision_tower." + key: value for key, value in shapes.items()}


def vision_weight_bytes(raw: dict, headers: Mapping[str, dict]) -> int:
    """Validate tower headers and return resident bytes without reading payloads.

    The shared checkpoint reader validates ranges, overlap, file size and index
    identity. This function validates the family schema. The caller accounts for
    the native affine projector separately, using its own per-module metadata.
    """
    sizes = {"BF16": 2}
    shapes = vision_shapes(raw)
    actual = {key: value for key, value in headers.items() if key.startswith("vision_tower.")}
    if set(actual) != set(shapes):
        raise ValueError("Gemma vision checkpoint must contain the complete floating-point tower")
    for key, shape in shapes.items():
        if tuple(actual[key].get("shape", ())) != shape or actual[key].get("dtype") not in sizes:
            raise ValueError(f"invalid or unsupported Gemma vision tensor: {key}")
    return sum(math.prod(shapes[key]) * sizes[info["dtype"]] for key, info in actual.items())


def projector_spec(raw: dict, headers: Mapping[str, dict]) -> tuple[int, int]:
    """Validate original packed projector tensors against their own quantization."""
    from .weights import quant_spec

    c = validate_vision_config(raw)
    name = "embed_vision.embedding_projection"
    bits, group = quant_spec(raw, name)
    h, width = raw["text_config"]["hidden_size"], c["hidden_size"]
    if width % group or width * bits % 32:
        raise ValueError("Gemma vision projector width does not fit its quantization layout")
    expected = {name + ".weight": ((h, width * bits // 32), "U32"),
                name + ".scales": ((h, width // group), "BF16"),
                name + ".biases": ((h, width // group), "BF16")}
    found = {key for key in headers if key.startswith("embed_vision.")}
    if found != set(expected):
        raise ValueError("Gemma vision requires its complete native affine projector")
    for key, (shape, dtype) in expected.items():
        if tuple(headers[key].get("shape", ())) != shape or headers[key].get("dtype") != dtype:
            raise ValueError(f"invalid Gemma vision projector tensor: {key}")
    return bits, group


@dataclass(frozen=True, slots=True)
class VisionFrame:
    pixels: np.ndarray                         # [padded patches, 3 * patch_size**2], CPU float32
    positions: np.ndarray                      # [padded patches, 2], CPU int64; (-1,-1) is padding
    soft_tokens: int
    kind: str                                  # image or video


@dataclass(frozen=True, slots=True)
class _CacheData:
    media_token_ids: tuple[int, ...]
    frame_identities: tuple[tuple, ...]
    image_replacements: tuple[str, ...]
    video_replacements: tuple[str, ...]
    processor_binding: str
    processor_owner: Any


class _CacheMetadata:
    """One optional payload owner shared by all immutable prepared descriptors.

    Registered CPU consumption retires before normal close. Engine containment
    calls the same close only after positive GPU/CPU retirement. Data clears
    before refund; an uncertain raw close is sticky and is never retried.
    """
    __slots__ = ("data", "credit", "nbytes", "registration", "failed_callback", "closed",
                 "failure", "close_error", "_lock")

    def __init__(self, credit, nbytes, failed_callback):
        self.data, self.credit, self.nbytes = None, credit, nbytes
        self.registration, self.failed_callback = None, failed_callback
        self.closed, self.failure, self.close_error = False, None, None
        self._lock = threading.Lock()

    def close(self):
        with self._lock:
            if self.closed:
                if self.registration is not None and self.registration.retiring:
                    self.registration = self.failed_callback = None
                return
            if self.close_error is not None:
                raise self.close_error
            # Every Prepared alias reads through this pointer. No base generation
            # token, frame, block or hash owner is changed by optional retirement.
            self.data = None
            self.failure = "metadata_retired"
            if self.registration is not None and self.registration.retiring:
                # Containment owns the registration handle on its stack.
                self.registration = self.failed_callback = None
            try:
                self.credit.close()
            except BaseException as error:
                self.failure, self.close_error = "metadata_close_failed", error
                raise
            self.credit, self.nbytes, self.closed = None, 0, True


@dataclass(frozen=True, slots=True)
class PreparedGemmaVision:
    token_ids: tuple[int, ...]
    frames: tuple[VisionFrame, ...]              # prompt order, including one entry per video frame
    blocks: tuple[tuple[int, int], ...]
    image_hashes: tuple[str, ...]
    video_hashes: tuple[str, ...]
    _cache_metadata: _CacheMetadata | None = None
    _cache_failure: str | None = "metadata_unfunded"

    def _cache_value(self, field, default):
        data = None if self._cache_metadata is None else self._cache_metadata.data
        return default if data is None else getattr(data, field)

    @property
    def media_token_ids(self):
        return self._cache_value("media_token_ids", ())

    @property
    def frame_identities(self):
        return self._cache_value("frame_identities", ())

    @property
    def image_replacements(self):
        return self._cache_value("image_replacements", ())

    @property
    def video_replacements(self):
        return self._cache_value("video_replacements", ())

    @property
    def processor_binding(self):
        return self._cache_value("processor_binding", None)

    @property
    def processor_owner(self):
        return self._cache_value("processor_owner", None)

    @property
    def cache_metadata_owner(self):
        return self._cache_metadata

    @property
    def cache_metadata_registration(self):
        return None if self._cache_metadata is None else self._cache_metadata.registration

    @property
    def cache_metadata_complete(self):
        owner = self._cache_metadata
        registration = None if owner is None else owner.registration
        return (owner is not None and owner.data is not None and not owner.closed
                and registration is not None and not registration.failed and not registration.retiring)

    @property
    def cache_metadata_failure(self):
        owner = self._cache_metadata
        if owner is None:
            return self._cache_failure
        if owner.failure is not None:
            return owner.failure
        return None if self.cache_metadata_complete else "metadata_unavailable"

    @property
    def cache_metadata_bytes(self):
        return 0 if self._cache_metadata is None else self._cache_metadata.nbytes

    @property
    def visual_tokens(self) -> int:
        return sum(end - start for start, end in self.blocks)


def retire_cache_metadata(prepared: PreparedGemmaVision):
    """Idempotently retire only shared optional provenance after media is done.

    The original prepared plan remains generation-valid, including old aliases.
    Failed owners remain funded for the existing engine containment protocol.
    """
    from providerone.cleanup import raise_failures

    owner = prepared.cache_metadata_owner
    if owner is None:
        return
    registration, failed = owner.registration, owner.failed_callback
    if registration is not None and (registration.failed or registration.retiring):
        registration.close()
        return
    primary, errors = None, [None, None]
    error_view = filter(lambda error: error is not None, errors)
    try:
        owner.close()
    except BaseException as error:
        primary = error
        if registration is not None:
            try:
                failed(primary, owner, close_failed=True)
            except BaseException as cleanup:
                errors[0] = cleanup
    if registration is not None:
        try:
            registration.close()
        except BaseException as cleanup:
            errors[1] = cleanup
    if primary is None:
        primary = errors[0] if errors[0] is not None else errors[1]
    if primary is not None:
        raise_failures(primary, error_view)
    owner.registration = owner.failed_callback = None


@dataclass(frozen=True, slots=True)
class EncodedGemmaVision:
    rows: tuple[int, ...]
    features: Any                              # [visual rows, text hidden], owned by this request
    blocks: tuple[tuple[int, int], ...]


def continued(prepared: PreparedGemmaVision, tokens: Sequence[int], config: dict) -> PreparedGemmaVision:
    """Reuse immutable prepared media when a continuation adds text tokens only."""
    tokens = tuple(int(token) for token in tokens)
    if tokens[:len(prepared.token_ids)] != prepared.token_ids:
        raise ValueError("a continued Gemma media prompt must start with the prepared prompt's tokens")
    if any(token in (config["image_token_id"], config["video_token_id"])
           for token in tokens[len(prepared.token_ids):]):
        raise ValueError("a continued Gemma media prompt may add text only")
    return replace(prepared, token_ids=tokens)


def rebind_prepared(prepared: PreparedGemmaVision, tokens: Sequence[int]) -> PreparedGemmaVision:
    """Rebind immutable prepared frames to canonical positions; no media owner is acquired.

    The frontend must retain the original request media owner through synchronous
    publication. This descriptor only borrows the exact same frame objects.
    """
    tokens = tuple(tokens)
    if (type(prepared) is not PreparedGemmaVision or prepared.cache_metadata_complete is not True
            or len(prepared.media_token_ids) != 2
            or len(prepared.frame_identities) != len(prepared.frames)
            or any(type(token) is not int or token < 0 for token in tokens)):
        raise ValueError("canonical Gemma media requires bound processor/token/frame authority")
    counts = [(f.kind, f.soft_tokens) for f in prepared.frames]
    if media_blocks(prepared.token_ids, *prepared.media_token_ids, counts) != prepared.blocks:
        raise ValueError("canonical Gemma media has inconsistent original block authority")
    for frame, identity in zip(prepared.frames, prepared.frame_identities):
        if (type(identity) is not tuple or len(identity) != 10
                or identity[0] != "gemma-prepared-frame-v1" or identity[1] != frame.kind
                or identity[5] != frame.soft_tokens or identity[6] != frame.pixels.shape
                or identity[7] != frame.positions.shape or identity[9] != prepared.processor_binding):
            raise ValueError("canonical Gemma media has inconsistent per-frame identity")
    blocks = media_blocks(tokens, *prepared.media_token_ids, counts)
    return replace(prepared, token_ids=tokens, blocks=blocks)


def prefix_media_tags(prepared: PreparedGemmaVision) -> tuple[tuple, ...]:
    """Atomic contextual tags; future frames never enter an earlier block identity."""
    if (prepared.cache_metadata_complete is not True or len(prepared.frame_identities) != len(prepared.frames)
            or len(prepared.blocks) != len(prepared.frames) or not prepared.processor_binding):
        raise ValueError("Gemma cache media lacks its per-frame preparation identity")
    rebound = rebind_prepared(prepared, prepared.token_ids)
    if rebound.blocks != prepared.blocks:
        raise ValueError("Gemma cache media has inconsistent block positions")
    return tuple((start, end, identity) for (start, end), identity in zip(prepared.blocks, prepared.frame_identities))


def media_blocks(tokens: Sequence[int], image_token: int, video_token: int,
                 kinds_and_counts: Sequence[tuple[str, int]]) -> tuple[tuple[int, int], ...]:
    """Match every expanded image/frame run to exactly one processor result."""
    runs, cursor = [], 0
    for kind, count in kinds_and_counts:
        if kind not in ("image", "video") or type(count) is not int or count <= 0:
            raise ValueError("invalid Gemma visual frame kind or soft-token count")
        while cursor < len(tokens) and tokens[cursor] not in (image_token, video_token):
            cursor += 1
        expected = image_token if kind == "image" else video_token
        end = cursor + count
        if end > len(tokens) or any(token != expected for token in tokens[cursor:end]):
            raise ValueError("Gemma image/frame placeholders do not match processed features")
        if end < len(tokens) and tokens[end] == expected:
            raise ValueError("Gemma image/frame placeholder run is longer than its features")
        runs.append((cursor, end))
        cursor = end
    if any(token in (image_token, video_token) for token in tokens[cursor:]):
        raise ValueError("Gemma prompt contains visual placeholders without features")
    return tuple(runs)


def _frame(pixels, positions, config: dict, kind: str) -> VisionFrame:
    """Own and validate standard-processor output before accelerator allocation."""
    p, xy = np.array(pixels, copy=True, order="C"), np.array(positions, copy=True, order="C")
    k, patch = config["pooling_kernel_size"], config["patch_size"]
    if (p.ndim != 2 or p.shape[1] != 3 * patch**2 or p.shape[0] == 0 or p.shape[0] % k**2
            or p.dtype != np.float32 or xy.shape != (p.shape[0], 2)
            or not np.issubdtype(xy.dtype, np.integer) or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)):
        raise ValueError("Gemma processor returned invalid patch pixels or positions")
    padding = np.all(xy == -1, axis=-1)
    n = int((~padding).sum())
    if n == 0 or n % k**2 or np.any(padding[:n]) or np.any(~padding[n:]):
        raise ValueError("Gemma patch padding must follow a nonempty pool-aligned spatial grid")
    valid = xy[:n]
    width, height = int(valid[:, 0].max()) + 1, int(valid[:, 1].max()) + 1
    if (width <= 0 or height <= 0 or width % k or height % k or width * height != n
            or max(width, height) > config["position_embedding_size"]
            or not np.array_equal(valid[:, 0], np.arange(n) % width)
            or not np.array_equal(valid[:, 1], np.arange(n) // width)):
        raise ValueError("Gemma patch positions must describe the processor's row-major spatial grid")
    if np.any(xy[n:] != -1):
        raise ValueError("Gemma patch padding positions must be (-1, -1)")
    xy = xy.astype(np.int64, copy=False)
    p.setflags(write=False)
    xy.setflags(write=False)
    return VisionFrame(p, xy, n // k**2, kind)


def _video_batch(pixels: np.ndarray, positions: np.ndarray, counts: Sequence[int]):
    """Validate frame order/counts for supported standard-processor layouts.

    Transformers5.22 concatenates videos in input order along the frame axis;
    earlier supported processors stack equal-length clips on a video axis.
    Both representations must describe exactly the requested sampled frames.
    """
    if pixels.ndim == 3 and positions.ndim == 3:
        if (pixels.shape[:2] != positions.shape[:2] or positions.shape[2] != 2
                or pixels.shape[0] != sum(counts)):
            raise ValueError("Gemma processor video batch does not match the declared video/frame counts")
        return pixels, positions
    if (pixels.ndim != 4 or positions.ndim != 4 or pixels.shape[:2] != positions.shape[:2]
            or pixels.shape[0] != len(counts) or any(count != pixels.shape[1] for count in counts)
            or pixels.shape[2] != positions.shape[2] or positions.shape[3] != 2):
        raise ValueError("Gemma processor video batch does not match the declared video/frame counts")
    frames = sum(counts)
    return pixels.reshape(frames, *pixels.shape[2:]), positions.reshape(frames, *positions.shape[2:])


def _video_identity(video):
    if video.timestamp_seconds is None:
        return video.content_hash  # Preserve existing CFR cache identity.
    digest = hashlib.sha256(b"providerone-gemma-video-pts-v1\0" + video.content_hash.encode())
    digest.update(np.asarray(video.timestamp_seconds, dtype=">f8").tobytes())
    return digest.hexdigest()


def _frame_content_hash(frame):
    """Logical RGB order, with at most one prepaid noncontiguous row copy."""
    digest = hashlib.sha256(np.asarray(frame.shape, dtype=">u8").tobytes())
    if frame.flags.c_contiguous:
        digest.update(memoryview(frame).cast("B"))
    else:
        for row in frame:
            digest.update(memoryview(np.ascontiguousarray(row)).cast("B"))
    return digest.hexdigest()


def _cache_metadata_bound(offsets, frames, row_copy_bytes):
    """Additional owned Python payload, excluding existing frame/pixel owners.

    The standard processor already constructs these replacement strings and
    offset records. Fund their additional retention and derived frame/tag/rebind
    headers before those owners are constructed. Allocator/RSS is not inferred.
    """
    source = sys.getsizeof(offsets)
    for item in offsets:
        source += sys.getsizeof(item)
        for value in item.values():
            source += sys.getsizeof(value)
            if type(value) is tuple:
                source += sum(sys.getsizeof(n) for n in value)
    pointer = struct.calcsize("P")
    tuple_header = sys.getsizeof(())
    integer = sys.getsizeof(sys.maxsize)
    frame = (tuple_header + 10 * pointer + 2 * (tuple_header + 2 * pointer)
             + 6 * integer + 2 * sys.getsizeof("0" * 64) + sys.getsizeof(b"0" * 8)
             + sys.getsizeof("gemma-prepared-frame-v1") + sys.getsizeof("video"))
    # Identities, tags and rebound blocks coexist, but immutable frame arrays,
    # token tuples, strings and the credit lease are shared, never double copied.
    containers = (3 * (tuple_header + frames * pointer)
                  + frames * (frame + tuple_header + 3 * pointer + 2 * integer
                              + tuple_header + 2 * pointer + 2 * integer))
    replacements = 2 * (tuple_header + len(offsets) * pointer)
    descriptor = 2 * (PreparedGemmaVision.__basicsize__ + tuple_header)
    shared = (_CacheMetadata.__basicsize__ + _CacheData.__basicsize__ + 2 * tuple_header
              + sys.getsizeof(threading.Lock()))
    return source + containers + replacements + descriptor + shared + row_copy_bytes


class GemmaVisionProcessor:
    """Local standard Transformers processor; decoding and resource limits stay external."""

    preserve_video_timestamps = True

    def __init__(self, raw: dict, processor: Any, size_function: Any, geometry: ProcessorGeometry | None = None):
        self.config = validate_vision_config(raw)
        self.processor, self.size_function = processor, size_function
        # Fast tokenizers configure padding/truncation state during __call__.
        # Keep that mutable CPU component private to one call; GPU encoding has
        # no shared request scratch and uses the caller's execution stream.
        self._processor_lock = threading.Lock()
        self.image_token, self.video_token = raw["image_token_id"], raw["video_token_id"]
        tokenizer = processor.tokenizer
        for name, token_id in (("image_token", self.image_token), ("video_token", self.video_token)):
            token = getattr(processor, name, None)
            if not isinstance(token, str) or not token or tokenizer.convert_tokens_to_ids(token) != token_id:
                raise ValueError(f"Gemma processor {name} differs from the checkpoint")
        for name in ("image_processor", "video_processor"):
            component = getattr(processor, name)
            # The pinned video processor defaults to normalization with mean0
            # and std1. Those exact finite operations preserve rescaled pixels;
            # a nonidentity normalization would change the tower's input.
            mean = np.asarray(getattr(component, "image_mean", None))
            std = np.asarray(getattr(component, "image_std", None))
            identity = (mean.shape in ((), (1,), (3,)) and std.shape in ((), (1,), (3,))
                        and np.all(mean == 0) and np.all(std == 1))
            if (component.patch_size != self.config["patch_size"]
                    or component.pooling_kernel_size != self.config["pooling_kernel_size"]
                    or not component.do_resize or not component.do_rescale or (component.do_normalize and not identity)
                    or component.rescale_factor != 1 / 255):
                raise ValueError(f"Gemma {name} is incompatible with the native vision tower")
        actual = ProcessorGeometry(processor.image_processor.max_soft_tokens, processor.video_processor.max_soft_tokens,
                                   self.config["patch_size"], self.config["pooling_kernel_size"])
        if geometry is not None and actual != geometry:
            raise ValueError("Gemma instantiated processor geometry differs from the admitted checkpoint metadata")
        self.geometry = actual
        self._binding = hashlib.sha256(json.dumps(
            {"vision": self.config, "geometry": [actual.image_soft_tokens, actual.video_soft_tokens,
             actual.patch_size, actual.pooling_kernel_size], "tokens": [self.image_token, self.video_token]},
            sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_directory(cls, model_dir: str | Path):
        from transformers import GemmaTokenizer
        from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
        from transformers.models.gemma4.image_processing_gemma4 import (
            Gemma4ImageProcessor,
            get_aspect_ratio_preserving_size,
        )
        from transformers.models.gemma4.processing_gemma4 import Gemma4Processor
        from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor

        from providerone.checkpoint_metadata import read_config, read_json, read_text

        path = Path(model_dir)
        raw = read_config(path)
        validate_vision_config(raw)
        geometry = processor_geometry(path)
        metadata = read_json(path, "processor_config.json") or {}
        if metadata.get("processor_class", "Gemma4Processor") != "Gemma4Processor":
            raise ValueError("native Gemma vision requires standard Gemma4Processor metadata")
        components = {}
        for name, component_class, type_key in (
                ("image_processor", Gemma4ImageProcessor, "image_processor_type"),
                ("video_processor", Gemma4VideoProcessor, "video_processor_type"),
                ("feature_extractor", Gemma4AudioFeatureExtractor, "feature_extractor_type")):
            options = metadata.get(name, {})
            if not isinstance(options, dict) or options.get(type_key, component_class.__name__) != component_class.__name__:
                raise ValueError(f"native Gemma vision requires standard {name} metadata")
            components[name] = component_class.from_dict(dict(options))
        tokenizer = GemmaTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        template = read_text(path, "chat_template.jinja")
        if template is None:
            template = metadata.get("chat_template")
        # The MLX checkpoint stores all component settings in this combined
        # file. Transformers 5.17's video from_pretrained path instead requires
        # video_preprocessor_config.json even when a combined file is present.
        # Construct its standard classes from the authoritative nested data;
        # an absent component uses that pinned class's documented defaults.
        options = {key: value for key, value in metadata.items()
                   if key not in {*components, "processor_class", "chat_template"}}
        processor = Gemma4Processor(tokenizer=tokenizer, chat_template=template, **components, **options)
        return cls(raw, processor, get_aspect_ratio_preserving_size, geometry=geometry)

    def _size(self, height: int, width: int, component) -> tuple[int, int]:
        if any(type(value) is not int or value <= 0 for value in (height, width)):
            raise ValueError("Gemma media dimensions must be positive integers")
        return self.size_function(height=height, width=width, patch_size=component.patch_size,
                                  max_patches=component.max_soft_tokens * component.pooling_kernel_size**2,
                                  pooling_kernel_size=component.pooling_kernel_size)

    def video_size(self, frames: int, height: int, width: int) -> tuple[int, int]:
        if type(frames) is not int or frames <= 0:
            raise ValueError("Gemma video must contain frames")
        return self._size(height, width, self.processor.video_processor)

    def prepare(self, rendered_prompt: str, images: Sequence[Any], *, videos: Sequence[Any] = (),
                max_prompt_tokens: int | None, max_visual_tokens: int = 4096,
                max_image_tokens: int | None = None, metadata_credit=None,
                metadata_register=None, metadata_failed=None) -> PreparedGemmaVision:
        from providerone.server.prompt_literals import RenderedPrompt, repair_media_tokens, trusted_prompt_text

        logical_prompt = rendered_prompt
        rendered_prompt = trusted_prompt_text(rendered_prompt)
        if (not images and not videos) or type(max_visual_tokens) is not int or max_visual_tokens <= 0:
            raise ValueError("Gemma preprocessing needs media and a positive visual-token budget")
        if max_prompt_tokens is not None and (type(max_prompt_tokens) is not int or max_prompt_tokens <= 0):
            raise ValueError("Gemma preprocessing needs a positive prompt-token budget")
        if max_image_tokens is not None and (type(max_image_tokens) is not int or max_image_tokens <= 0):
            raise ValueError("Gemma image-token budget must be positive")
        if (rendered_prompt.count(self.processor.image_token) != len(images)
                or rendered_prompt.count(self.processor.video_token) != len(videos)):
            raise ValueError("Gemma rendered prompt must contain exactly one marker per image or video")
        # Determine exact output counts before the processor allocates patch arrays.
        image_counts, video_counts = [], []
        for image in images:
            h, w = self._size(image.height, image.width, self.processor.image_processor)
            count = h * w // (self.config["patch_size"] * self.config["pooling_kernel_size"])**2
            if max_image_tokens is not None and count > max_image_tokens:
                raise ValueError("Gemma image exceeds the image-token budget")
            image_counts.append(count)
        for video in videos:
            h, w = self.video_size(int(video.frames.shape[0]), int(video.frames.shape[1]), int(video.frames.shape[2]))
            count = h * w // (self.config["patch_size"] * self.config["pooling_kernel_size"])**2
            video_counts.append((len(video.indices), count))
        if len({frames for frames, _ in video_counts}) > 1:
            # Equal sampled lengths remain the declared native region across
            # standard processor layouts; never pad or drop requested frames.
            raise ValueError("Gemma video requests require clips with the same sampled frame count")
        if sum(image_counts) + sum(n * count for n, count in video_counts) > max_visual_tokens:
            raise ValueError("Gemma processed media exceeds the visual-token budget")
        kwargs = {"text": rendered_prompt, "return_tensors": "np", "add_special_tokens": False,
                  "padding": False, "truncation": False, "return_text_replacement_offsets": True}
        if images:
            kwargs["images"] = [[image.to_pil() for image in images]]
        if videos:
            from transformers.video_utils import VideoMetadata

            class ActualPTS(VideoMetadata):
                @property
                def timestamps(self):
                    return list(self.actual_times)

            metadata = []
            for video in videos:
                # VideoInput already validates finite, ordered, frame-aligned
                # presentation times. Keep the native CFR contract when absent.
                metadata_type = VideoMetadata if video.timestamp_seconds is None else ActualPTS
                item = metadata_type(total_num_frames=max(video.indices) + 1, fps=video.fps,
                                     frames_indices=list(video.indices))
                if video.timestamp_seconds is not None:
                    item.actual_times = video.timestamp_seconds
                metadata.append(item)
            kwargs.update(videos=[np.array(video.frames, copy=True) for video in videos], do_sample_frames=False,
                          video_metadata=metadata)
        with self._processor_lock:
            result = self.processor(**kwargs)
        ids = np.asarray(result["input_ids"])
        if ids.ndim != 2 or ids.shape[0] != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Gemma processor returned invalid prompt token IDs")
        tokens = tuple(int(i) for i in ids[0])
        if isinstance(logical_prompt, RenderedPrompt):
            tokens = tuple(repair_media_tokens(logical_prompt, self.processor.tokenizer.backend_tokenizer, tokens))
        if max_prompt_tokens is not None and len(tokens) > max_prompt_tokens:
            raise ValueError(f"context length exceeds {max_prompt_tokens} tokens after Gemma media expansion")
        by_kind = {"image": [], "video": []}
        for kind, pixels_key, positions_key, expected in (
                ("image", "pixel_values", "image_position_ids", image_counts),
                ("video", "pixel_values_videos", "video_position_ids", [c for n, c in video_counts for _ in range(n)])):
            if not expected:
                continue
            pixels, positions = np.asarray(result[pixels_key]), np.asarray(result[positions_key])
            if kind == "video":
                pixels, positions = _video_batch(pixels, positions, [n for n, _ in video_counts])
            if pixels.ndim != 3 or positions.ndim != 3 or len(pixels) != len(expected) or len(positions) != len(expected):
                raise ValueError("Gemma processor returned an incorrect image/frame count")
            for p, xy, count in zip(pixels, positions, expected):
                frame = _frame(p, xy, self.config, kind)
                if frame.soft_tokens != count:
                    raise ValueError("Gemma processor geometry differs from its declared resize geometry")
                by_kind[kind].append(frame)
        # Reorder processor image/video batches to the actual mixed prompt order.
        queues = {kind: iter(frames) for kind, frames in by_kind.items()}
        frames, cursor = [], 0
        while cursor < len(tokens):
            token = tokens[cursor]
            if token not in (self.image_token, self.video_token):
                cursor += 1
                continue
            kind = "image" if token == self.image_token else "video"
            frame = next(queues[kind], None)
            if frame is None:
                raise ValueError("Gemma visual placeholders have no matching processed image/frame")
            frames.append(frame)
            cursor += frame.soft_tokens
        if any(next(queue, None) is not None for queue in queues.values()):
            raise ValueError("Gemma processed images/frames have no matching prompt placeholders")
        blocks = media_blocks(tokens, self.image_token, self.video_token, [(f.kind, f.soft_tokens) for f in frames])
        base = PreparedGemmaVision(tokens, tuple(frames), blocks, tuple(i.content_hash for i in images),
                                   tuple(_video_identity(v) for v in videos))
        offsets = result.get("text_replacement_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 1
                or len(offsets[0]) != len(images) + len(videos)
                or any(type(item) is not dict or item.get("type") not in ("image", "video")
                       or type(item.get("replacement")) is not str for item in offsets[0])):
            return replace(base, _cache_failure="processor_expansion_unavailable")
        offsets = offsets[0]
        from providerone.cleanup import raise_failures, rollback
        from providerone.server.errors import CapacityError
        from providerone.server.host_payload import current

        row_copy = max((video.frames.shape[2] * video.frames.shape[3] * video.frames.itemsize
                        for video in videos if not video.frames.flags.c_contiguous), default=0)
        amount, lease, owner = _cache_metadata_bound(offsets, len(frames), row_copy), None, current()
        registration = cache_owner = None
        errors = [None, None]
        error_view = filter(lambda error: error is not None, errors)
        previous = 0 if owner is None else owner.claims.get("canonical-media", 0)
        if not all(callable(callback) for callback in (metadata_register, metadata_failed)):
            return replace(base, _cache_failure="metadata_containment_unavailable")
        try:
            if owner is not None:
                owner.set("canonical-media", previous + amount, allow_wait=False)
                lease = owner.borrow()  # Same paid claim; request close cannot retire this CPU borrower.
            elif all(callable(callback) for callback in (metadata_credit, metadata_register, metadata_failed)):
                lease = metadata_credit(amount)
                if lease is None or not callable(getattr(lease, "close", None)):
                    raise TypeError("Gemma metadata credit requires its owned close lease")
            else:
                return replace(base, _cache_failure="metadata_credit_unavailable")
            cache_owner = _CacheMetadata(lease, amount, metadata_failed)
            registration = metadata_register(cache_owner)
            cache_owner.registration = registration
            if registration is None or not callable(getattr(registration, "close", None)):
                raise TypeError("Gemma metadata capture requires its pre-effect registration")
        except (CapacityError, MemoryError) as primary:
            if lease is not None:
                try:
                    lease.close()
                except BaseException as cleanup:
                    errors[0] = cleanup
                    raise_failures(primary, error_view)
            if owner is not None:
                try:
                    owner.set("canonical-media", previous, allow_wait=False)
                except BaseException as cleanup:
                    errors[0] = cleanup
                    raise_failures(primary, error_view)
            return base
        except BaseException as primary:
            if lease is not None:
                rollback(lease, primary, lease.close)
            raise
        try:
            image_replacements = tuple(item["replacement"] for item in offsets if item["type"] == "image")
            video_replacements = tuple(item["replacement"] for item in offsets if item["type"] == "video")
            origins = {"image": iter((image.content_hash, None, ordinal)
                                      for ordinal, image in enumerate(images)), "video": iter(
                (_frame_content_hash(video.frames[ordinal]),
                 struct.pack(">d", float(video.timestamp_seconds[ordinal] if video.timestamp_seconds is not None
                                          else video.indices[ordinal] / video.fps)), int(video.indices[ordinal]))
                for video in videos for ordinal in range(len(video.indices)))}
            identities = []
            for frame in frames:
                content, pts, ordinal = next(origins[frame.kind])
                digest = hashlib.sha256(memoryview(frame.pixels).cast("B"))
                digest.update(memoryview(frame.positions).cast("B"))
                identities.append(("gemma-prepared-frame-v1", frame.kind, content, pts, int(ordinal),
                                   int(frame.soft_tokens), tuple(int(n) for n in frame.pixels.shape),
                                   tuple(int(n) for n in frame.positions.shape), digest.hexdigest(), self._binding))
            cache_owner.data = _CacheData((self.image_token, self.video_token), tuple(identities),
                                          image_replacements, video_replacements, self._binding, self.processor)
            return replace(base, _cache_metadata=cache_owner, _cache_failure=None)
        except BaseException as primary:
            if registration is not None:
                try:
                    metadata_failed(primary, cache_owner)
                except BaseException as cleanup:
                    errors[0] = cleanup
                try:
                    registration.close()
                except BaseException as cleanup:
                    errors[1] = cleanup
                raise_failures(primary, error_view)
            elif owner is not None:
                rollback(owner, primary, lambda: owner.set("canonical-media", previous, allow_wait=False))
            raise

    def canonical_tokens(self, prepared: PreparedGemmaVision, rendered_prompt: str) -> tuple[int, ...]:
        """Token-only standard expansion of the same prepared media; no processor pixels/refetch."""
        from providerone.server.prompt_literals import RenderedPrompt, repair_media_tokens, trusted_prompt_text

        text = trusted_prompt_text(rendered_prompt)
        if (prepared.cache_metadata_complete is not True or prepared.processor_owner is not self.processor
                or prepared.processor_binding != self._binding
                or text.count(self.processor.image_token) != len(prepared.image_replacements)
                or text.count(self.processor.video_token) != len(prepared.video_replacements)
                or not callable(getattr(self.processor, "get_text_with_replacements", None))):
            raise ValueError("Gemma canonical media requires its original processor expansion authority")
        with self._processor_lock:
            expanded, _ = self.processor.get_text_with_replacements(
                [text], images_replacements=list(prepared.image_replacements),
                videos_replacements=list(prepared.video_replacements))
            result = self.processor.tokenizer(expanded, add_special_tokens=False, padding=False,
                                              truncation=False, return_tensors="np")
        ids = np.asarray(result["input_ids"])
        if ids.ndim != 2 or ids.shape[0] != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Gemma canonical tokenizer returned invalid token IDs")
        tokens = tuple(int(i) for i in ids[0])
        if isinstance(rendered_prompt, RenderedPrompt):
            tokens = tuple(repair_media_tokens(rendered_prompt, self.processor.tokenizer.backend_tokenizer, tokens))
        rebind_prepared(prepared, tokens)  # Prove all retained media survived canonical tokenization.
        return tokens


def _norm(x, weight, eps: float):
    import torch

    values = x.float()
    values = values * torch.pow(values.square().mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        values = values * weight.float()
    return values.to(x.dtype)


def _rope(x, positions, inverse):
    import torch

    axes = x.chunk(2, dim=-1)
    rotated = []
    for i, values in enumerate(axes):
        frequency = positions[..., i, None].float() * inverse
        angle = torch.cat((frequency, frequency), dim=-1)
        cos, sin = angle.cos().to(x.dtype).unsqueeze(2), angle.sin().to(x.dtype).unsqueeze(2)
        first, second = values.chunk(2, dim=-1)
        rotated.append(values * cos + torch.cat((-second, first), dim=-1) * sin)
    return torch.cat(rotated, dim=-1)


class GemmaCudaVision:
    """Read-only resident tower; encode scratch and returned features are request owned.

    ``weights`` and ``projector`` are loaded once by the native model owner.
    All tower parameters must retain their checkpoint floating-point dtype.
    The projector is the native affine Linear with its own module quantization.
    Calls run on the engine's execution stream; model readiness must be published
    before the engine starts concurrent request streams.
    No global mutable scratch, input mutation, cross-request feature cache or
    hidden CPU model fallback exists here.
    """

    # Responses embedded video normalizes to the same bounded video_url route
    # as Chat; no URL/file-id or audio capability is implied by this declaration.
    responses_video = True
    preserve_video_timestamps = GemmaVisionProcessor.preserve_video_timestamps
    # True: ``_tower`` receives frames without padding rows (its caller strips them) and attends without a mask, so
    # SDPA may select a mask-free kernel. This resident tower keeps its masked call for every (padded) frame.
    unpadded_attention = False

    def __init__(self, raw: dict, weights: Mapping[str, Any], projector: Any,
                 frontend: GemmaVisionProcessor | None = None):
        import torch

        self.config = validate_vision_config(raw)
        schema = vision_shapes(raw)
        selected = {key: value for key, value in weights.items() if key.startswith("vision_tower.")}
        if set(selected) != set(schema):
            raise ValueError("Gemma vision requires its complete floating-point tensor schema")
        first = selected["vision_tower.patch_embedder.input_proj.weight"]
        if first.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("Gemma vision requires native floating-point tower weights")
        for key, value in selected.items():
            if tuple(value.shape) != schema[key] or value.device != first.device or value.dtype != first.dtype:
                raise ValueError(f"Gemma vision tensor shape/device/dtype differs: {key}")
        self.weights = {key.removeprefix("vision_tower."): value for key, value in selected.items()}
        self.projector, self.frontend = projector, frontend
        self.raw_config = raw
        self.device, self.dtype = first.device, first.dtype
        self.hidden_size = raw["text_config"]["hidden_size"]
        self.image_token, self.video_token = raw["image_token_id"], raw["video_token_id"]
        self.media_tokens = frozenset((self.image_token, self.video_token))
        self.videos = True
        self.image_limits = None
        self.image_tokens = 4096
        c = self.config
        self.inverse = 1 / (c["rope_parameters"]["rope_theta"] ** (
            torch.arange(0, c["head_dim"] // 2, 2, dtype=torch.float32, device=self.device) / (c["head_dim"] // 2)))

    def prepare(self, *args, **kwargs):
        if self.frontend is None:
            raise ValueError("Gemma vision CPU processor is not configured")
        for name in ("metadata_credit", "metadata_register", "metadata_failed"):
            kwargs.setdefault(name, getattr(self, name, None))
        return self.frontend.prepare(*args, **kwargs)

    def continued(self, prepared: PreparedGemmaVision, tokens: Sequence[int]) -> PreparedGemmaVision:
        return continued(prepared, tokens, self.raw_config)

    def canonical_tokens(self, prepared: PreparedGemmaVision, rendered_prompt: str) -> tuple[int, ...]:
        if self.frontend is None:
            raise ValueError("Gemma vision CPU processor is not configured")
        return self.frontend.canonical_tokens(prepared, rendered_prompt)

    def rebind_prepared(self, prepared: PreparedGemmaVision, tokens: Sequence[int]) -> PreparedGemmaVision:
        return rebind_prepared(prepared, tokens)

    def retire_cache_metadata(self, prepared: PreparedGemmaVision):
        return retire_cache_metadata(prepared)

    def video_size(self, *args):
        if self.frontend is None:
            raise ValueError("Gemma vision CPU processor is not configured")
        return self.frontend.video_size(*args)

    def warm(self) -> None:
        """Prepare the native operators using one minimal spatial pooling block."""
        import torch

        c = self.config
        k = c["pooling_kernel_size"]
        positions = np.stack(np.meshgrid(np.arange(k), np.arange(k), indexing="xy"), axis=-1).reshape(-1, 2)
        frame = _frame(np.zeros((k**2, 3 * c["patch_size"]**2), dtype=np.float32), positions, c, "image")
        with torch.inference_mode():
            self._features(frame)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

    def _features(self, frame: VisionFrame):
        import torch

        # Copy request arrays: Torch must never borrow immutable NumPy storage.
        pixels = torch.tensor(frame.pixels, dtype=torch.float32, device=self.device)[None]
        positions = torch.tensor(frame.positions, dtype=torch.int64, device=self.device)[None]
        return self._tower(pixels, positions)

    # Projection and cross-shard sum hooks of ``_tower``. This resident tower applies each checkpoint matrix
    # whole (F.linear in the weights' dtype) and has no shards; the eight-V100 provider's tensor-parallel tower
    # (families/gemma4/sm70/vision.py) supplies its own operand precision and its ranks' FP32 sum.
    def _linear(self, x, weight):
        from torch.nn import functional as F

        return F.linear(x, weight)

    def _reduce(self, partial):
        return partial

    def _tower(self, pixels, positions):
        """Tower + projector of one frame: ``pixels`` [1, patches, 3 * patch**2] FP32 and ``positions``
        [1, patches, 2] int64 ((-1, -1) padding) on the tower's device. Heads are this tower's own (all of them, or
        a rank's shard: the q/k/v widths decide); row-parallel o/down partials pass through ``_reduce``."""
        from torch.nn import functional as F

        w, c = self.weights, self.config
        padding = (positions == -1).all(-1)
        xy = positions.clamp_min(0)
        hidden = self._linear((2 * (pixels - 0.5)).to(self.dtype), w["patch_embedder.input_proj.weight"])
        table = w["patch_embedder.position_embedding_table"]
        positional = F.embedding(xy[..., 0], table[0]) + F.embedding(xy[..., 1], table[1])
        hidden = hidden + positional.masked_fill(padding[..., None], 0)
        mask = None if self.unpadded_attention else (~padding)[:, None, None, :]
        eps, dim = c["rms_norm_eps"], c["head_dim"]
        for layer in range(c["num_hidden_layers"]):
            b = f"encoder.layers.{layer}."
            normalized = _norm(hidden, w[b + "input_layernorm.weight"], eps)
            projected = []
            for name in ("q", "k", "v"):
                values = self._linear(normalized, w[b + f"self_attn.{name}_proj.linear.weight"])
                values = values.reshape(1, values.shape[1], -1, dim)
                values = _norm(values, w.get(b + f"self_attn.{name}_norm.weight"), eps)
                if name != "v":
                    values = _rope(values, positions, self.inverse)
                projected.append(values.transpose(1, 2))
            attention = F.scaled_dot_product_attention(*projected, attn_mask=mask, dropout_p=0.0, scale=1.0)
            rows = attention.shape[2]
            attention = attention.transpose(1, 2).reshape(1, rows, -1)
            attention = self._reduce(self._linear(attention, w[b + "self_attn.o_proj.linear.weight"]))
            hidden = hidden + _norm(attention, w[b + "post_attention_layernorm.weight"], eps)
            normalized = _norm(hidden, w[b + "pre_feedforward_layernorm.weight"], eps)
            gate = F.gelu(self._linear(normalized, w[b + "mlp.gate_proj.linear.weight"]), approximate="tanh")
            up = self._linear(normalized, w[b + "mlp.up_proj.linear.weight"])
            mlp = self._reduce(self._linear(gate * up, w[b + "mlp.down_proj.linear.weight"]))
            hidden = hidden + _norm(mlp, w[b + "post_feedforward_layernorm.weight"], eps)
        return self.projector(_norm(self._pool(hidden, positions, padding), None, eps))

    def _pool(self, hidden, positions, padding):
        """Spatial pooling and FP32 cancellation before restoring working precision."""
        from torch.nn import functional as F

        c, w = self.config, self.weights
        hidden = hidden.masked_fill(padding[..., None], 0)
        xy = positions.clamp_min(0)
        k = c["pooling_kernel_size"]
        output_length = hidden.shape[1] // k**2
        width = xy[..., 0].max(-1, keepdim=True).values + 1
        pool_ids = xy[..., 0] // k + (width // k) * (xy[..., 1] // k)
        pool_weights = F.one_hot(pool_ids, output_length).float() / k**2
        pooled = (pool_weights.transpose(1, 2) @ hidden.float()).to(hidden.dtype)
        valid = pool_weights.ne(0).any(1)
        # Installed Transformers 5.17 keeps expansion and standardization in
        # FP32; rounding either operation to BF16 before cancellation changes
        # image features. Restore the working dtype only after standardization.
        pooled = (pooled.float() * math.sqrt(c["hidden_size"]))[valid]
        if c.get("standardize", False):
            pooled = (pooled - w["std_bias"].float()) * w["std_scale"].float()
        return pooled.to(self.dtype)

    def encode(self, prepared: PreparedGemmaVision, prompt: Sequence[int]) -> EncodedGemmaVision:
        return self.encode_suffix(prepared, prompt, 0)

    def encode_suffix(self, prepared: PreparedGemmaVision, prompt: Sequence[int], start: int) -> EncodedGemmaVision:
        """Encode only complete uncached blocks, retaining absolute language positions."""
        if tuple(prompt) != prepared.token_ids or len(prepared.frames) != len(prepared.blocks):
            raise ValueError("Gemma prepared vision belongs to different prompt tokens")
        blocks = media_blocks(prompt, self.image_token, self.video_token,
                              [(f.kind, f.soft_tokens) for f in prepared.frames])
        if blocks != prepared.blocks:
            raise ValueError("Gemma prepared vision has inconsistent visual blocks")
        if (type(start) is not int or not 0 <= start <= len(prompt)
                or any(begin < start < end for begin, end in blocks)):
            raise ValueError("Gemma cached cut must preserve whole bidirectional visual blocks")
        pending = [(frame, block) for frame, block in zip(prepared.frames, blocks) if block[0] >= start]
        if not pending:
            return EncodedGemmaVision((), None, ())
        import torch

        with torch.inference_mode():
            parts = [self._features(frame) for frame, _ in pending]
            if any(tuple(part.shape) != (frame.soft_tokens, self.hidden_size)
                   for part, (frame, _) in zip(parts, pending)):
                raise ValueError("Gemma tower output does not match its image/frame placeholders")
            features = torch.cat(parts, dim=0).contiguous()
        suffix_blocks = tuple(block for _, block in pending)
        rows = tuple(i for begin, end in suffix_blocks for i in range(begin, end))
        return EncodedGemmaVision(rows, features, suffix_blocks)
