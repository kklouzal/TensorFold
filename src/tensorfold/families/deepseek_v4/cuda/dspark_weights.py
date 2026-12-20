"""DeepSeek-V4.1-Flash DSpark head (``mtp.0..2``) weights for one rank of the SM70 TP8 x (ETP4 x EP2) lane.

Sources: the official release (``deepseek-ai/DeepSeek-V4.1-Flash-1017`` rev 1bae0e10, shards 44-46) or the drop-in
fine-tune (``Avifenesh/DeepSeek-V4.1-Flash-DSpark-drafter-ft`` ``fp8/mtp-ft.safetensors``); both are read through
their ``model.safetensors.index.json`` and hold the same 2,401 ``mtp.*`` tensors in the same formats. The 1214
release (``deepseek-ai/DeepSeek-V4.1-Flash-1214``) keeps the 1017 configuration and tensor set unchanged.

A llama.cpp DSpark GGUF (``convert_hf_to_gguf.py --dspark``, architecture ``dflash``; ``GGUFDraft``) holds the
same head: dense matmuls as BF16 (the converter's FP8 x E8M0 product, exact in BF16, so the FP16 bank below is the
same), routed experts as ggml ``block_mxfp4`` (the same codes and E8M0 bytes, regrouped; ``mxfp4_from_gguf``
restores this lane's byte order exactly), norms, gate, HC and the confidence head as F32.

- 25 dense matmuls: FP8 E4M3FN with one UE8M0 (E8M0) scale per 32x32 block. Decoded ONCE to FP16 at load: the
  value is fp8 * 2^(s - 127) (s == 0 is 2^-127, as upstream's bitcast), rounded to FP16. 1Cat-vLLM's
  ``fp8_block32_linear`` (``vllm/models/deepseek_v41/fp8_linear.py`` @4d57473d) dequantizes each tile with exactly
  this product and ``.to(float16)`` before its FP16 MMA, so the FP16 bank is the same operand his GEMM sees.
  Each rank audits its owned dense values (all values in audit-only mode): FP16 overflow, flush to zero and inexact
  rounding are counted with their worst cases. Nonfinite decoded values and FP16 overflow are refused.
- Routed experts (128 per stage, top-3): MXFP4 -- int8 bytes holding two E2M1 codes (low nibble = even element)
  and one E8M0 scale per 32 inputs. Kept as the original bytes (``tensorfold.cuda.sm70.mxfp4_ds41``).
- BF16 norms, the router gate and the confidence head: widened to FP32 (exact; upstream keeps them FP32).
  The Markov embedding and head stay in their exact BF16 (upstream rounds the embedding to FP16, which the audit
  shows is lossy; ``MarkovGreedy`` reads the head's BF16 bits). HC (mHC) coefficients, sinks and gate biases are FP32.
- Unused: ``ffn.gate.bias_vl`` (vision routing bias; upstream ``draft_weight_name`` drops it).

Layout (TP8 attention/dense like ``weights.py``): rank r holds 8 query heads (wq_b rows [4096 r, +4096), sinks
[8 r, +8)), output group r (wo_a rows [1024 r, +1024)), wo_b input columns [1024 r, +1024), shared-expert rows
[288 r, +288), main_proj output rows [640 r, +640) and Markov head vocabulary rows [16160 r, +16160) (the target
head's vocabulary shard); wq_a, wkv, norms, gate, HC, the Markov embedding and the confidence head are replicated. Experts are
ETP4 x EP2: group g = r // ETP holds experts [64 g, +64), slice t = r % ETP holds gate/up rows [576 t, +576) and
down input columns [576 t, +576). ``world == 1`` (rank 0) holds everything (unit tests, single-GPU checks).
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

if TYPE_CHECKING:
    from .weights import Geometry

STAGES = 3
HIDDEN = 5120
EXPERTS = 128
TOP_K = 3
INTER = 2304
HEADS = 64
HEAD_DIM = 512
Q_LORA = 1280
O_GROUPS = 8
O_LORA = 1024
VOCAB = 129280
MARKOV_RANK = 256
BLOCK = 5
RING = 256
NOISE = 128799
TAPS = (37, 38, 39)
_DENSE_SHAPES = {
    "attn.wq_a": (Q_LORA, HIDDEN),
    "attn.wq_b": (HEADS * HEAD_DIM, Q_LORA),
    "attn.wkv": (HEAD_DIM, HIDDEN),
    "attn.wo_a": (O_GROUPS * O_LORA, HEADS * HEAD_DIM // O_GROUPS),
    "attn.wo_b": (HIDDEN, O_GROUPS * O_LORA),
    "ffn.shared_experts.w1": (INTER, HIDDEN),
    "ffn.shared_experts.w2": (HIDDEN, INTER),
    "ffn.shared_experts.w3": (INTER, HIDDEN),
    "main_proj": (HIDDEN, len(TAPS) * HIDDEN),
}
FP16_MIN_NORMAL = 2.0 ** -14


# ------------------------------------------------------------------------------------------ safetensors
_DTYPES = {"F32": (np.float32, 4), "BF16": (np.uint16, 2), "F16": (np.float16, 2), "F8_E4M3": (np.uint8, 1),
           "F8_E8M0": (np.uint8, 1), "I8": (np.uint8, 1), "U8": (np.uint8, 1)}


class Checkpoint:
    """``mtp.*`` tensors of a safetensors index; read-only maps, slices copied out on read."""

    gguf = False

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).resolve(strict=True)
        index_path = (self.directory / "model.safetensors.index.json").resolve(strict=True)
        if not index_path.is_relative_to(self.directory):
            raise ValueError("DSpark tensor index must be within the supplied bundle")
        index = json.loads(index_path.read_text())["weight_map"]
        self.entries: dict[str, tuple[Path, str, tuple, int]] = {}
        files = sorted({f for name, f in index.items() if name.startswith("mtp.")})
        self._maps: dict[Path, np.memmap] = {}
        for name in files:
            path = (self.directory / name).resolve(strict=True)
            if not path.is_relative_to(self.directory) or not path.is_file():
                raise ValueError("DSpark tensor shard must be a file within the supplied bundle")
            with open(path, "rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                if not 2 <= size <= 64 << 20:
                    raise ValueError(f"{path}: implausible safetensors header size {size}")
                header = json.loads(stream.read(size))
            header.pop("__metadata__", None)
            total = path.stat().st_size
            for tensor, meta in header.items():
                if not tensor.startswith("mtp.") or index.get(tensor) != name:
                    continue
                kind = meta["dtype"]
                if kind not in _DTYPES:
                    raise ValueError(f"{tensor}: unsupported dtype {kind}")
                start, end = meta["data_offsets"]
                shape = tuple(meta["shape"])
                if (type(start) is not int or type(end) is not int
                        or any(type(dim) is not int or dim < 0 for dim in shape)):
                    raise ValueError(f"{tensor}: invalid tensor extent")
                if not 0 <= start <= end or 8 + size + end > total or end - start != math.prod(shape) * _DTYPES[kind][1]:
                    raise ValueError(f"{tensor}: data range does not match its shape/dtype")
                self.entries[tensor] = (path, kind, shape, 8 + size + start)
        missing = sorted(n for n, f in index.items() if n.startswith("mtp.") and n not in self.entries)
        if missing:
            raise ValueError(f"{self.directory}: index tensors missing from their shards: {missing[:4]}")

    def kind(self, name):
        return self.entries[name][1]

    def shape(self, name):
        return self.entries[name][2]

    def array(self, name) -> np.ndarray:
        """A read-only view of the mapped tensor (numpy dtype of ``_DTYPES``)."""
        path, kind, shape, offset = self.entries[name]
        if path not in self._maps:
            self._maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        dtype, width = _DTYPES[kind]
        raw = self._maps[path][offset:offset + math.prod(shape) * width]
        return raw.view(dtype).reshape(shape)


# llama.cpp DSpark GGUF names (conversion/deepseek41.py DeepseekV41DSparkModel) for the official ``mtp.*`` names.
_GGUF_STAGE = {
    "attn.wq_a.weight": "attn_q_a.weight", "attn.wq_b.weight": "attn_q_b.weight", "attn.wkv.weight": "attn_kv.weight",
    "attn.wo_a.weight": "attn_output_a.weight", "attn.wo_b.weight": "attn_output_b.weight",
    "attn.q_norm.weight": "attn_q_a_norm.weight", "attn.kv_norm.weight": "attn_kv_a_norm.weight",
    "attn.attn_sink": "attn_sinks.weight", "attn_norm.weight": "attn_norm.weight", "ffn_norm.weight": "ffn_norm.weight",
    "ffn.gate.weight": "ffn_gate_inp.weight", "ffn.gate.bias": "exp_probs_b.bias",
    "ffn.shared_experts.w1.weight": "ffn_gate_shexp.weight", "ffn.shared_experts.w3.weight": "ffn_up_shexp.weight",
    "ffn.shared_experts.w2.weight": "ffn_down_shexp.weight",
    **{f"hc_{b}_{part}": f"hc_{b}_{part}.weight" for b in ("attn", "ffn") for part in ("fn", "scale", "base")},
}
_GGUF_EXPERTS = {"w1": "ffn_gate_exps.weight", "w3": "ffn_up_exps.weight", "w2": "ffn_down_exps.weight"}
_GGUF_ROOT = {"mtp.0.main_proj.weight": "fc.weight", "mtp.0.main_norm.weight": "enc.output_norm.weight",
              "mtp.2.norm.weight": "output_norm.weight", "mtp.2.markov_head.embed.weight": "markov_w1.weight",
              "mtp.2.markov_head.head.weight": "markov_w2.weight",
              "mtp.2.confidence_head.proj.weight": "conf_proj.weight"}
_GGUF_DENSE = {"attn.wq_a": "attn_q_a", "attn.wq_b": "attn_q_b", "attn.wkv": "attn_kv", "attn.wo_a": "attn_output_a",
               "attn.wo_b": "attn_output_b", "ffn.shared_experts.w1": "ffn_gate_shexp",
               "ffn.shared_experts.w3": "ffn_up_shexp", "ffn.shared_experts.w2": "ffn_down_shexp"}
_GGUF_TYPES = {0: "F32", 30: "BF16", 39: "MXFP4"}
MXFP4_BLOCK = 17                                    # ggml block_mxfp4: one E8M0 byte, then 16 bytes of 32 codes


def _gguf_tensors() -> dict[str, tuple[str, tuple[int, ...]]]:
    """Every tensor of the admitted DSpark GGUF: name -> (type, NumPy-order shape)."""
    rank = HEADS * HEAD_DIM // O_GROUPS
    stage = {"attn_q_a.weight": ("BF16", (Q_LORA, HIDDEN)), "attn_q_b.weight": ("BF16", (HEADS * HEAD_DIM, Q_LORA)),
             "attn_kv.weight": ("BF16", (HEAD_DIM, HIDDEN)), "attn_output_a.weight": ("BF16", (O_GROUPS * O_LORA, rank)),
             "attn_output_b.weight": ("BF16", (HIDDEN, O_GROUPS * O_LORA)), "attn_q_a_norm.weight": ("F32", (Q_LORA,)),
             "attn_kv_a_norm.weight": ("F32", (HEAD_DIM,)), "attn_sinks.weight": ("F32", (HEADS,)),
             "attn_norm.weight": ("F32", (HIDDEN,)), "ffn_norm.weight": ("F32", (HIDDEN,)),
             "ffn_gate_inp.weight": ("F32", (EXPERTS, HIDDEN)), "exp_probs_b.bias": ("F32", (EXPERTS,)),
             "ffn_gate_shexp.weight": ("BF16", (INTER, HIDDEN)), "ffn_up_shexp.weight": ("BF16", (INTER, HIDDEN)),
             "ffn_down_shexp.weight": ("BF16", (HIDDEN, INTER)),
             "ffn_gate_exps.weight": ("MXFP4", (EXPERTS, INTER, HIDDEN)),
             "ffn_up_exps.weight": ("MXFP4", (EXPERTS, INTER, HIDDEN)),
             "ffn_down_exps.weight": ("MXFP4", (EXPERTS, HIDDEN, INTER))}
    for b in ("attn", "ffn"):
        stage |= {f"hc_{b}_fn.weight": ("F32", (24, 4 * HIDDEN)), f"hc_{b}_scale.weight": ("F32", (3,)),
                  f"hc_{b}_base.weight": ("F32", (24,))}
    out = {f"blk.{i}.{name}": spec for i in range(STAGES) for name, spec in stage.items()}
    return out | {"fc.weight": ("BF16", (HIDDEN, len(TAPS) * HIDDEN)), "enc.output_norm.weight": ("F32", (HIDDEN,)),
                  "output_norm.weight": ("F32", (HIDDEN,)), "markov_w1.weight": ("BF16", (VOCAB, MARKOV_RANK)),
                  "markov_w2.weight": ("BF16", (VOCAB, MARKOV_RANK)),
                  "conf_proj.weight": ("F32", (1, HIDDEN + MARKOV_RANK))}


def check_gguf_metadata(metadata) -> None:
    """The ``dflash`` metadata must describe the admitted V4.1 DSpark head (the 1017 config, which 1214 keeps)."""
    a = "dflash."
    want = {"general.architecture": "dflash", a + "block_count": STAGES, a + "embedding_length": HIDDEN,
            a + "feed_forward_length": INTER, a + "expert_feed_forward_length": INTER, a + "attention.head_count": HEADS,
            a + "attention.head_count_kv": 1, a + "attention.key_length": HEAD_DIM,
            a + "attention.value_length": HEAD_DIM, a + "attention.q_lora_rank": Q_LORA,
            a + "attention.sliding_window": 128, a + "attention.output_group_count": O_GROUPS,
            a + "attention.output_lora_rank": O_LORA, a + "attention.compress_ratios": (0,) * STAGES,
            a + "rope.dimension_count": 64, a + "expert_count": EXPERTS, a + "expert_used_count": TOP_K,
            a + "expert_shared_count": 1, a + "expert_weights_norm": True, a + "expert_gating_func": 4,
            a + "hyper_connection.count": 4, a + "hyper_connection.sinkhorn_iterations": 20,
            a + "hyper_connection.single_pass": True, a + "block_size": BLOCK, a + "target_layers": TAPS,
            a + "has_confidence_head": True}
    floats = {a + "expert_weights_scale": 1.5, a + "rope.freq_base": 10000.0,
              a + "attention.layer_norm_rms_epsilon": 1e-20, a + "hyper_connection.epsilon": 1e-6}
    got = {key: metadata.get(key) for key in want}
    bad = {key: value for key, value in got.items() if value != want[key] or type(value) is not type(want[key])}
    bad |= {key: metadata.get(key) for key, value in floats.items()
            if type(metadata.get(key)) is not float or not math.isclose(metadata[key], value, rel_tol=1e-6)}
    for key in (a + "swiglu_clamp_exp", a + "swiglu_clamp_shexp"):
        if metadata.get(key) != (10.0,) * STAGES:
            bad[key] = metadata.get(key)
    tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, (list, tuple)) or len(tokens) != VOCAB:
        bad["tokenizer.ggml.tokens"] = None if tokens is None else len(tokens)
    if metadata.get("tokenizer.ggml.mask_token_id", NOISE) != NOISE:
        bad["tokenizer.ggml.mask_token_id"] = metadata["tokenizer.ggml.mask_token_id"]
    if bad:
        raise ValueError(f"DSpark GGUF metadata differs from the admitted V4.1 DSpark head: {bad}")


class GGUFDraft:
    """A llama.cpp DSpark GGUF read under the official ``mtp.*`` names (``Checkpoint``'s interface).

    Dense and small tensors are read-only views of the mapped file; a routed expert ``mtp.i.ffn.experts.e.wN.weight``
    is expert e's ``block_mxfp4`` rows, uint8 [rows, columns / 32, 17] (``mxfp4_from_gguf`` splits them)."""

    gguf = True

    def __init__(self, path: str | Path):
        from tensorfold.gguf_file import GGUFCheckpoint

        self.path = Path(path).resolve(strict=True)
        ck = GGUFCheckpoint.open(self.path)
        if len(ck.paths) != 1:
            raise ValueError("a DSpark GGUF is one file")
        check_gguf_metadata(ck.metadata)
        want = _gguf_tensors()
        if set(ck.tensors) != set(want):
            missing, extra = sorted(set(want) - set(ck.tensors)), sorted(set(ck.tensors) - set(want))
            raise ValueError(f"DSpark GGUF tensors differ from the admitted head: missing {missing[:4]}, "
                             f"unexpected {extra[:4]}")
        for name, (kind, shape) in want.items():
            t = ck.tensors[name]
            if _GGUF_TYPES.get(t.ggml_type) != kind or t.shape != shape:
                raise ValueError(f"{name}: GGUF {_GGUF_TYPES.get(t.ggml_type, t.ggml_type)} {t.shape}, expected "
                                 f"{kind} {shape}")
        self.tensors = ck.tensors
        self._map = None

    def _gguf_name(self, name: str) -> tuple[str, int | None]:
        if name in _GGUF_ROOT:
            return _GGUF_ROOT[name], None
        m = re.fullmatch(r"mtp\.(\d)\.ffn\.experts\.(\d+)\.(w[123])\.weight", name)
        if m and int(m[1]) < STAGES and int(m[2]) < EXPERTS:
            return f"blk.{m[1]}.{_GGUF_EXPERTS[m[3]]}", int(m[2])
        m = re.fullmatch(r"mtp\.(\d)\.(.+)", name)
        if m and int(m[1]) < STAGES and m[2] in _GGUF_STAGE:
            return f"blk.{m[1]}.{_GGUF_STAGE[m[2]]}", None
        raise KeyError(name)

    def kind(self, name):
        return _GGUF_TYPES[self.tensors[self._gguf_name(name)[0]].ggml_type]

    def shape(self, name):
        tensor, expert = self._gguf_name(name)
        shape = self.tensors[tensor].shape
        return shape if expert is None else shape[1:]

    def array(self, name) -> np.ndarray:
        tensor, expert = self._gguf_name(name)
        t = self.tensors[tensor]
        if self._map is None:
            self._map = np.memmap(self.path, dtype=np.uint8, mode="r")
        raw = self._map[t.offset:t.offset + t.nbytes]
        if t.ggml_type == 39:
            return raw.reshape(EXPERTS, t.shape[1], t.shape[2] // 32, MXFP4_BLOCK)[expert]
        return raw.view(np.float32 if t.ggml_type == 0 else np.uint16).reshape(t.shape)


def mxfp4_from_gguf(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ggml ``block_mxfp4`` uint8 [..., n, 17] -> (codes uint8 [..., 16 n], E8M0 scales uint8 [..., n]) in this lane's
    order: byte k of a group holds element 2k (low nibble) and 2k+1 (high). ggml byte j holds element j (low) and
    j + 16 (high); the 4-bit codes and the scale byte are the same values (ggml doubles its table and halves the
    scale), so this only moves bits (the inverse of llama.cpp's ``repack_mxfp4_blocks``)."""
    q = blocks[..., 1:]
    elements = torch.cat((q & 0x0F, q >> 4), dim=-1)
    codes = elements[..., 0::2] | (elements[..., 1::2] << 4)
    return codes.flatten(-2), blocks[..., 0].contiguous()


def bf16_to_fp32(bits: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((bits.astype(np.uint32) << 16).view(np.float32).copy())


def fp8_block_decode(codes: np.ndarray, scales: np.ndarray, device="cpu") -> torch.Tensor:
    """FP8 E4M3FN [N, K] x E8M0 [N/32, K/32] -> exact FP32 values (2^(s-127); fp8 NaN codes are refused), computed
    on ``device`` (the same exact operations on any device; the loader decodes on the GPU)."""
    n, k = codes.shape
    if scales.shape != (-(-n // 32), -(-k // 32)):
        raise ValueError("FP8 block scales do not cover the weight in 32x32 blocks")
    c = torch.from_numpy(np.array(codes)).to(device)
    if bool(((c & 0x7F) == 0x7F).any()):
        raise ValueError("FP8 weight holds NaN codes")
    values = c.view(torch.float8_e4m3fn).float()
    exponent = torch.from_numpy(np.array(scales)).to(device).to(torch.int32)
    scale = torch.ldexp(torch.ones((), dtype=torch.float64, device=exponent.device), exponent.double() - 127).float()
    scale = scale.repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)[:, :k]
    return values * scale                       # power-of-two scaling: exact in FP32 (2^-127 is FP32 subnormal)


def _dense_fp8_arrays(ck: Checkpoint, name: str, shape: tuple[int, int], rows: slice | None, cols: slice | None):
    weight, scale = name + ".weight", name + ".scale"
    if ck.kind(weight) != "F8_E4M3" or ck.kind(scale) != "F8_E8M0":
        raise ValueError(f"{name}: expected FP8 E4M3 weight with E8M0 block scales")
    if ck.shape(weight) != shape:
        raise ValueError(f"{name}: FP8 weight shape {ck.shape(weight)} differs from {shape}")
    if ck.shape(scale) != tuple(-(-size // 32) for size in shape):
        raise ValueError(f"{name}: FP8 block scales do not cover the weight in 32x32 blocks")

    code_slices, scale_slices = [], []
    for size, owned in zip(shape, (rows, cols)):
        if owned is None:
            code_slices.append(slice(None))
            scale_slices.append(slice(None))
            continue
        start, stop = owned.start, owned.stop
        if owned.step is not None or not 0 <= start < stop <= size or start % 32 or (stop % 32 and stop != size):
            raise ValueError(f"{name}: invalid FP8 block ownership {owned} for extent {size}")
        code_slices.append(owned)
        scale_slices.append(slice(start // 32, -(-stop // 32)))
    return ck.array(weight)[tuple(code_slices)], ck.array(scale)[tuple(scale_slices)]


# ---------------------------------------------------------------------------------------------- audit
@dataclass
class TensorAudit:
    name: str
    source: str            # checkpoint dtype
    target: str            # kept dtype
    count: int
    nonzero: int = 0
    overflow: int = 0      # finite values beyond FP16 (become inf)
    flushed: int = 0       # nonzero values that become 0 in FP16
    subnormal: int = 0     # nonzero values kept as FP16 subnormals
    inexact: int = 0       # values whose FP16 differs from the exact value (includes flushed/subnormal rounding)
    max_abs: float = 0.0
    min_abs_nonzero: float = 0.0
    worst_rel: float = 0.0  # largest |fp16 - exact| / |exact| among nonzero values
    worst_value: float = 0.0

    def line(self):
        return (f"{self.name:48s} {self.source:>7s}->{self.target:<5s} n={self.count:>11d} max={self.max_abs:.4g} "
                f"min_nz={self.min_abs_nonzero:.4g} overflow={self.overflow} flushed={self.flushed} "
                f"subnormal={self.subnormal} inexact={self.inexact} worst_rel={self.worst_rel:.3g}"
                f"@{self.worst_value:.4g}")


def audit_fp16(name: str, source: str, exact: torch.Tensor) -> tuple[torch.Tensor, TensorAudit]:
    """The FP16 rounding of ``exact`` and its audit."""
    half = exact.half()
    a = TensorAudit(name, source, "F16", exact.numel())
    magnitude = exact.abs()
    nz = magnitude != 0
    a.nonzero = int(nz.sum())
    a.max_abs = float(magnitude.max()) if exact.numel() else 0.0
    a.min_abs_nonzero = float(magnitude[nz].min()) if a.nonzero else 0.0
    back = half.float()
    a.overflow = int((torch.isinf(back) & torch.isfinite(exact)).sum())
    a.flushed = int((nz & (back == 0)).sum())
    a.subnormal = int((nz & (back != 0) & (back.abs() < FP16_MIN_NORMAL)).sum())
    differ = back != exact
    a.inexact = int(differ.sum())
    if a.inexact:
        rel = torch.where(nz & differ, (back - exact).abs() / magnitude.clamp_min(1e-45), torch.zeros_like(exact))
        rel = torch.where(torch.isinf(back), torch.full_like(rel, float("inf")), rel)
        at = int(rel.flatten().argmax())
        a.worst_rel, a.worst_value = float(rel.flatten()[at]), float(exact.flatten()[at])
    return half, a


@dataclass
class Audit:
    tensors: list = field(default_factory=list)
    expert_scale_min: int = 255
    expert_scale_max: int = 0
    expert_scale_hist: dict = field(default_factory=dict)

    def add(self, a: TensorAudit):
        self.tensors.append(a)

    def problems(self):
        return [a for a in self.tensors if a.overflow or a.flushed or a.inexact]

    def report(self):
        lines = [a.line() for a in self.tensors]
        lines.append(f"expert E8M0 scale exponents s-127 in [{self.expert_scale_min - 127}, "
                     f"{self.expert_scale_max - 127}]")
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------- layout
@dataclass(frozen=True)
class Layout:
    rank: int = 0
    world: int = 1
    etp: int = 1

    def __post_init__(self):
        if self.world not in (1, 8) or not 0 <= self.rank < self.world or self.etp not in (1, 4) \
                or (self.world == 1) != (self.etp == 1):
            raise ValueError("DSpark head layouts: world 1 (etp 1) or TP8 x (ETP4 x EP2)")

    @property
    def ep(self):
        return self.world // self.etp

    @property
    def heads(self):
        return HEADS // self.world

    @property
    def experts(self):
        return range((self.rank // self.etp) * (EXPERTS // self.ep), (self.rank // self.etp + 1) * (EXPERTS // self.ep))

    @property
    def expert_rows(self):
        part = INTER // self.etp
        return range((self.rank % self.etp) * part, (self.rank % self.etp + 1) * part)

    def rows(self, total):
        part = total // self.world
        return slice(self.rank * part, (self.rank + 1) * part)


@dataclass
class Stage:
    index: int
    wq_a: torch.Tensor          # FP16 [1280, 5120]
    q_norm: torch.Tensor        # FP32 [1280]
    wq_b: torch.Tensor          # FP16 [heads*512, 1280]
    wkv: torch.Tensor           # FP16 [512, 5120]
    kv_norm: torch.Tensor       # FP32 [512]
    wo_a: torch.Tensor          # FP16 [groups, 1024, 4096]
    wo_b: torch.Tensor          # FP16 [5120, groups*1024]
    sink: torch.Tensor          # FP32 [heads]
    attn_norm: torch.Tensor     # FP32 [5120]
    ffn_norm: torch.Tensor      # FP32 [5120]
    hc: dict                    # FP32 attn_fn [24,20480], attn_scale [3], attn_base [24], ffn_*
    gate: torch.Tensor          # FP32 [128, 5120]
    gate_bias: torch.Tensor     # FP32 [128]
    sh_gate: torch.Tensor       # FP16 [rows, 5120]
    sh_up: torch.Tensor         # FP16 [rows, 5120]
    sh_down: torch.Tensor       # FP16 [5120, rows]
    exp_gate: torch.Tensor      # uint8 [E_local, R, 2560] MXFP4 codes
    exp_gate_scale: torch.Tensor  # uint8 [E_local, R, 160]
    exp_up: torch.Tensor
    exp_up_scale: torch.Tensor
    exp_down: torch.Tensor      # uint8 [E_local, 5120, R/2]
    exp_down_scale: torch.Tensor  # uint8 [E_local, 5120, R/32]


@dataclass
class DSparkWeights:
    layout: Layout
    main_proj: torch.Tensor     # FP16 [5120 / world, 15360] (this rank's output rows)
    main_norm: torch.Tensor     # FP32 [5120]
    norm: torch.Tensor          # FP32 [5120]
    markov_embed: torch.Tensor  # BF16 [129280, 256] (exact; upstream rounds to FP16, see load)
    markov_head: torch.Tensor   # BF16 [129280 / world, 256] (this rank's vocabulary rows)
    confidence: torch.Tensor    # FP32 [1, 5376]
    stages: list
    first_expert: int
    audit: Audit


def check_config(directory: str | Path) -> dict:
    directory = Path(directory).resolve(strict=True)
    config_path = (directory / "config.json").resolve(strict=True)
    if not config_path.is_relative_to(directory):
        raise ValueError("DSpark configuration must be within the supplied bundle")
    raw = json.loads(config_path.read_text())
    c = raw.get("text_config") or raw
    got = (c["hidden_size"], c["moe_intermediate_size"], c.get("dspark_n_routed_experts"),
           c.get("dspark_num_experts_per_tok"), tuple(c.get("dspark_target_layer_ids", ())), c.get("dspark_block_size"),
           c.get("dspark_markov_rank"), c.get("dspark_noise_token_id"), c["num_attention_heads"], c["head_dim"],
           c["q_lora_rank"], c["o_groups"], c["o_lora_rank"], c["vocab_size"], c["sliding_window"], c["hc_mult"],
           c.get("num_nextn_predict_layers"), c["swiglu_limit"], c["routed_scaling_factor"])
    want = (HIDDEN, INTER, EXPERTS, TOP_K, TAPS, BLOCK, MARKOV_RANK, NOISE, HEADS, HEAD_DIM, Q_LORA, O_GROUPS, O_LORA,
            VOCAB, 128, 4, STAGES, 10.0, 1.5)
    if got != want:
        raise ValueError(f"DSpark head geometry {got} differs from the admitted V4.1 DSpark contract {want}")
    return c


def ft_layout(target: Geometry, *, rank: int, world: int, vocab_first: int) -> Layout:
    """Bind the FT draft layout to the current target's trained taps and vocabulary shard."""
    if type(rank) is not int or type(world) is not int:
        raise ValueError("DSpark FT rank and world must be integers")
    layout = Layout(rank, world, etp=4)
    dimensions = (target.hidden, target.layers, target.heads, target.head_dim, target.q_lora,
                  target.o_groups, target.o_lora, target.vocab, target.window, target.hc, target.dspark_layers)
    if (dimensions != (HIDDEN, 40, HEADS, HEAD_DIM, Q_LORA, O_GROUPS, O_LORA, VOCAB, 128, 4, TAPS)
            or type(vocab_first) is not int or vocab_first != layout.rows(VOCAB).start):
        raise ValueError("DSpark draft requires the complete V4.1 target and its matching vocabulary ownership")
    return layout


def load_ft(root: str | Path, target: Geometry, *, rank: int, world: int, vocab_first: int,
            device: torch.device) -> DSparkWeights:
    """Load the draft head on its owning rank before later pool sizing: ``root`` is an FT bundle directory
    (``ft`` weights, ``official`` configuration) or a llama.cpp DSpark ``.gguf`` file."""
    layout = ft_layout(target, rank=rank, world=world, vocab_first=vocab_first)
    root = Path(root).resolve(strict=True)
    if root.is_file():
        if root.suffix.lower() != ".gguf":
            raise ValueError("a DSpark draft file must be a .gguf")
        return cast(DSparkWeights, load(root, layout=layout, device=device))
    weights = (root / "ft").resolve(strict=True)
    config = (root / "official").resolve(strict=True)
    if any(not path.is_dir() or not path.is_relative_to(root) for path in (weights, config)):
        raise ValueError("DSpark FT weights and configuration must be within the supplied bundle")
    return cast(DSparkWeights, load(weights, layout=layout, device=device, config_dir=config))


def load(directory: str | Path, *, layout: Layout = Layout(), device="cuda", config_dir: str | Path | None = None,
         audit_only: bool = False) -> DSparkWeights | Audit:
    """Load one rank's DSpark head, or audit the full dense banks on CPU with ``audit_only``. ``directory`` is a
    safetensors index directory, or a DSpark GGUF file (which carries its own configuration)."""
    if Path(directory).is_file():
        if config_dir is not None:
            raise ValueError("a DSpark GGUF carries its own configuration")
        ck: Checkpoint | GGUFDraft = GGUFDraft(directory)
    else:
        check_config(config_dir or directory)
        ck = Checkpoint(directory)
    audit = Audit()
    device = torch.device(device)

    def put(t):
        if audit_only:
            return None
        t = t.contiguous().to(device)
        # Do not retain unrelated rows when a parameter is a view into a larger allocation.
        return t.clone() if t.untyped_storage().nbytes() > t.numel() * t.element_size() else t

    def fp32(name):
        kind = ck.kind(name)
        arr = ck.array(name)
        if kind == "F32":
            value = torch.from_numpy(np.array(arr))
        elif kind == "BF16":
            value = bf16_to_fp32(arr)
        else:
            raise ValueError(f"{name}: expected F32/BF16, found {kind}")
        audit.add(TensorAudit(name, kind, "F32", value.numel(), int((value != 0).sum()),
                              max_abs=float(value.abs().max())))
        return value

    def dense(name, rows=None, cols=None):
        shape = _DENSE_SHAPES[name.split(".", 2)[2]]
        where = "cpu" if audit_only else device
        if ck.gguf:
            bits = ck.array(name + ".weight")
            if not audit_only:
                bits = bits[rows or slice(None), cols or slice(None)]
            exact = (torch.from_numpy(np.array(bits)).to(where).to(torch.int32) << 16).view(torch.float32)
            bank, a = audit_fp16(name, "BF16", exact)
        else:
            codes, scales = _dense_fp8_arrays(ck, name, shape, None if audit_only else rows,
                                              None if audit_only else cols)
            bank, a = audit_fp16(name, "F8_E4M3", fp8_block_decode(codes, scales, where))
        audit.add(a)
        if not math.isfinite(a.max_abs):
            raise ValueError(f"{name}: nonfinite values after FP8 decode; FP16 bank refused")
        if a.overflow:
            raise ValueError(f"{name}: {a.overflow} values overflow FP16 (max {a.max_abs}); FP16 bank refused")
        return bank

    lay = layout
    stages = []
    first = lay.experts.start
    for i in range(STAGES):
        p = f"mtp.{i}."
        # TP8 runs every stage's attention requestwise in FP32 arithmetic (dspark_stage0._bank) over these FP16
        # banks: products of FP16 values are exact in FP32, so no widened copy is kept.
        hc = {f"{b}_{part}": put(fp32(p + f"hc_{b}_{part}")) for b in ("attn", "ffn") for part in ("fn", "scale", "base")}
        heads = lay.rows(HEADS)
        wq_b = dense(p + "attn.wq_b", rows=slice(heads.start * HEAD_DIM, heads.stop * HEAD_DIM))
        groups = lay.rows(O_GROUPS)
        wo_a = put(dense(p + "attn.wo_a", rows=slice(groups.start * O_LORA, groups.stop * O_LORA)))
        if wo_a is not None:
            wo_a = wo_a.view(groups.stop - groups.start, O_LORA, -1)
        wo_b = dense(p + "attn.wo_b", cols=slice(groups.start * O_LORA, groups.stop * O_LORA))
        shared = lay.rows(INTER)
        sink = fp32(p + "attn.attn_sink")[heads]
        expert = {}
        rows = lay.expert_rows
        for w, key in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
            codes, scales = [], []
            for e in lay.experts:
                n = p + f"ffn.experts.{e}.{w}"
                if ck.gguf:
                    # The checked [rows, columns / 32, 17] blocks of expert e; this rank's rows or input groups.
                    b = ck.array(n + ".weight")
                    b = b[:, rows.start // 32:rows.stop // 32] if w == "w2" else b[rows.start:rows.stop]
                    hist = np.bincount(np.asarray(b[..., 0]).ravel(), minlength=256)
                    for v in np.nonzero(hist)[0]:
                        audit.expert_scale_hist[int(v)] = audit.expert_scale_hist.get(int(v), 0) + int(hist[v])
                    if not audit_only:
                        codes.append(torch.from_numpy(np.array(b)))
                    continue
                if ck.kind(n + ".weight") != "I8" or ck.kind(n + ".scale") != "F8_E8M0":
                    raise ValueError(f"{n}: expected MXFP4 int8 pairs with E8M0 scales")
                c, s = ck.array(n + ".weight"), ck.array(n + ".scale")
                want = ((INTER, HIDDEN // 2), (INTER, HIDDEN // 32)) if w != "w2" else \
                    ((HIDDEN, INTER // 2), (HIDDEN, INTER // 32))
                if (c.shape, s.shape) != want:
                    raise ValueError(f"{n}: MXFP4 shapes {c.shape}/{s.shape} differ from {want}")
                if w == "w2":
                    c, s = c[:, rows.start // 2:rows.stop // 2], s[:, rows.start // 32:rows.stop // 32]
                else:
                    c, s = c[rows.start:rows.stop], s[rows.start:rows.stop]
                hist = np.bincount(np.asarray(s).ravel(), minlength=256)
                for v in np.nonzero(hist)[0]:
                    audit.expert_scale_hist[int(v)] = audit.expert_scale_hist.get(int(v), 0) + int(hist[v])
                if not audit_only:
                    codes.append(torch.from_numpy(np.array(c)))
                    scales.append(torch.from_numpy(np.array(s)))
            if not audit_only and ck.gguf:
                expert[key], expert[key + "_scale"] = mxfp4_from_gguf(torch.stack(codes).to(device))
            elif not audit_only:
                expert[key] = torch.stack(codes).to(device)
                expert[key + "_scale"] = torch.stack(scales).to(device)
        if audit.expert_scale_hist:
            audit.expert_scale_min = min(audit.expert_scale_hist)
            audit.expert_scale_max = max(audit.expert_scale_hist)
        stage = Stage(
            index=i,
            wq_a=put(dense(p + "attn.wq_a")), q_norm=put(fp32(p + "attn.q_norm.weight")),
            wq_b=put(wq_b), wkv=put(dense(p + "attn.wkv")), kv_norm=put(fp32(p + "attn.kv_norm.weight")),
            wo_a=wo_a, wo_b=put(wo_b), sink=put(sink),
            attn_norm=put(fp32(p + "attn_norm.weight")), ffn_norm=put(fp32(p + "ffn_norm.weight")), hc=hc,
            gate=put(fp32(p + "ffn.gate.weight")), gate_bias=put(fp32(p + "ffn.gate.bias")),
            sh_gate=put(dense(p + "ffn.shared_experts.w1", rows=shared)),
            sh_up=put(dense(p + "ffn.shared_experts.w3", rows=shared)),
            sh_down=put(dense(p + "ffn.shared_experts.w2", cols=shared)),
            exp_gate=expert.get("gate"), exp_gate_scale=expert.get("gate_scale"),
            exp_up=expert.get("up"), exp_up_scale=expert.get("up_scale"),
            exp_down=expert.get("down"), exp_down_scale=expert.get("down_scale"))
        stages.append(stage)
    main_proj = put(dense("mtp.0.main_proj", rows=lay.rows(HIDDEN)))
    main_norm = put(fp32("mtp.0.main_norm.weight"))
    norm = put(fp32("mtp.2.norm.weight"))
    # Upstream loads this BF16 table into an FP16 nn.Embedding; the audit shows that rounding flushes/overflows
    # values (see the report), so it is kept in its exact checkpoint BF16 (same bytes as FP16; every consumer
    # widens the gathered row to FP32).
    embed_bits = ck.array("mtp.2.markov_head.embed.weight")
    _, a = audit_fp16("mtp.2.markov_head.embed.weight", "BF16", bf16_to_fp32(embed_bits))
    a.target = "BF16"
    audit.add(a)
    embed = torch.from_numpy(np.array(embed_bits).view(np.int16)).view(torch.bfloat16)
    head_bits = ck.array("mtp.2.markov_head.head.weight")
    head = torch.from_numpy(np.array(head_bits[lay.rows(VOCAB)]).view(np.int16)).view(torch.bfloat16)
    confidence = fp32("mtp.2.confidence_head.proj.weight")
    if audit_only:
        return audit
    return DSparkWeights(lay, main_proj, main_norm, norm, put(embed), put(head), put(confidence), stages,
                         first, audit)
