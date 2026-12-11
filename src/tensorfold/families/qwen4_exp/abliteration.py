"""Admission of a rank-1 "abliteration" LoRA adapter as one fused residual projection (``--abliteration-lora``).

An abliteration edit removes a direction ``u`` (unit, hidden-sized) from every write into the residual stream:
each writer W becomes W' = (I - s u u^T) W and each token embedding row e becomes e - s u (u . e). A llama.cpp LoRA
adapter can carry exactly that edit as rank-1 pairs with lora_b == u and lora_a == -(u^T W) at every writer, applied
by llama.cpp as W + scale * alpha / rank * lora_b @ lora_a (token_embd: e[tok] + scale * alpha / rank * lora_b *
lora_a[tok]). Because the projection P = I - s u u^T is linear and identical for every writer, the CUDA forward
applies P once to each writer's output instead of adding a per-weight LoRA (``cuda/residual_edit.py``): to every
main decoder layer's attention or DeltaNet output, its MoE output (routed experts and the shared expert), each n-gram
(PLE) layer's value projection, and the token embedding rows. The MTP head's own layer is not a site.

That fused form equals the adapter only for this structure, so admission is fail-closed (``admit``):

* the adapter is a GGUF ``general.type`` adapter, ``adapter.type`` lora, with the target's ``general.architecture``;
* every tensor is a ``<site>.lora_a``/``<site>.lora_b`` pair, rank 1 at every site: lora_a F32, F16 or BF16 values,
  lora_b F32 (``B_TOLERANCE`` is float32 rounding; an F16/BF16 unit vector's own rounding exceeds it);
* the site set is exactly the target's residual writers (``residual_writers``): token_embd, and per main decoder
  layer (MTP layers excluded) its mixer output (ssm_out or attn_output), ffn_down_exps and ffn_down_shexp, plus
  ple_value on n-gram layers; no other site, none missing;
* every lora_b (every expert's of a stacked site too) is the same unit vector u within float32 rounding
  (``B_TOLERANCE``);
* where the target site is stored unquantized (F32, F16, BF16), lora_a matches -(u^T W) (token_embd: -(E u)) within
  ``A_TOLERANCE`` relative error. A quantized target site (Q8_0, K-quants, ...) cannot be checked exactly against the
  adapter's lora_a, which was computed from the unquantized original; such sites are reported as unchecked. There
  the fused form projects the quantized weight's output (P W_q x), while the adapter adds the original's projection
  (W_q x - s u u^T W x): they differ by s u u^T (W - W_q) x, the quantization error along u alone.

The effective scale is llama.cpp's: user scale * alpha / rank when ``adapter.lora_alpha`` is set and nonzero, else
the user scale. Validation reads only the adapter and the target's unquantized writer tensors, on the CPU, before
any CUDA allocation.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Every lora_b must equal the first within this L2 distance (a float32 unit vector's own rounding is ~1e-7).
B_TOLERANCE = 1e-6
# lora_a vs -(u^T W) on unquantized target sites: relative L2 error. This is an admission gate separating an adapter
# derived from these weights (the published Uncensored edit of Qwen4-35B-A3B: 0 on its BF16 ssm_out, attn_output and
# ffn_down_shexp sites, 9.8e-3 on blk.1.ple_value) from an unrelated rank-1 adapter (relative error of order 1). It
# bounds the fused projection's departure from the adapter at such a site: in operator norm, ||delta_fused -
# delta_adapter|| = s ||a - a'|| <= A_TOLERANCE * s ||a'||, i.e. at most 2% of the adapter's own edit there.
A_TOLERANCE = 0.02
_UNQUANTIZED = {0: "<f4", 1: "<f2", 30: "<u2"}          # ggml F32, F16, BF16
_WRITERS = ("ffn_down_exps", "ffn_down_shexp", "ssm_out", "attn_output", "ple_value")
_LAYER_SITE = re.compile(r"blk\.(\d+)\.(" + "|".join(_WRITERS) + r")\.weight")
EMBEDDING = "token_embd.weight"


@dataclass(frozen=True)
class ResidualEdit:
    """An admitted edit: the direction ``u`` (float32 [hidden]), the effective scale and the site inventory."""

    direction: np.ndarray
    scale: float
    user_scale: float
    alpha: float
    sites: tuple[str, ...]
    checked: tuple[tuple[str, float], ...]     # (unquantized site, lora_a relative error), in site order
    unchecked: tuple[str, ...]                 # quantized target sites
    adapter: str

    @property
    def identity(self) -> dict:
        """What the edit's numerics depend on: the direction's float32 bytes and the effective scale."""
        return {"direction_sha256": hashlib.sha256(self.direction.tobytes()).hexdigest(), "scale": self.scale}

    def layer_kinds(self, layer: int) -> frozenset[str]:
        prefix = f"blk.{layer}."
        return frozenset(site[len(prefix):-len(".weight")] for site in self.sites if site.startswith(prefix))

    def describe(self) -> str:
        worst = max((error for _site, error in self.checked), default=None)
        return (f"abliteration: {len(self.sites)} sites, scale {self.scale:g} (user {self.user_scale:g}, alpha "
                f"{self.alpha:g}); lora_a checked at {len(self.checked)} unquantized sites"
                + ("" if worst is None else f" (max relative error {worst:.2e})")
                + f", {len(self.unchecked)} quantized sites unchecked")


def _values(tensor) -> np.ndarray:
    """An unquantized GGUF tensor's values as float32 in NumPy order."""
    count = math.prod(tensor.shape)
    raw = np.fromfile(tensor.path, dtype=_UNQUANTIZED[tensor.ggml_type], count=count, offset=tensor.offset)
    if raw.size != count:
        raise ValueError(f"{tensor.name}: truncated tensor payload")
    if tensor.ggml_type == 30:
        raw = (raw.astype(np.uint32) << 16).view(np.float32)
    return raw.astype(np.float32, copy=False).reshape(tensor.shape)


def _field(metadata, key, kind, default=None):
    value = metadata.get(key, default)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ValueError(f"GGUF {key} must be {kind.__name__}")
    return value


def residual_writers(target) -> dict:
    """The target's residual writer tensors by name: token_embd and each main decoder layer's writers (MTP excluded).

    Requires the family's structure: per main layer exactly one mixer output (ssm_out or attn_output), and both the
    routed (ffn_down_exps) and the shared (ffn_down_shexp) expert down projections."""
    metadata = target.metadata
    arch = metadata.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ValueError("the target GGUF names no general.architecture")
    blocks = _field(metadata, f"{arch}.block_count", int)
    nextn = _field(metadata, f"{arch}.nextn_predict_layers", int, 0)
    main = blocks - nextn
    if not 0 < main <= blocks:
        raise ValueError("the target GGUF's block_count/nextn_predict_layers leave no main decoder layer")
    if EMBEDDING not in target.tensors:
        raise ValueError("the target GGUF has no token_embd.weight")
    writers = {EMBEDDING: target.tensors[EMBEDDING]}
    for name, tensor in target.tensors.items():
        match = _LAYER_SITE.fullmatch(name)
        if match is not None and int(match.group(1)) < main:
            writers[name] = tensor
    for layer in range(main):
        kinds = {k for k in _WRITERS if f"blk.{layer}.{k}.weight" in writers}
        if len(kinds & {"ssm_out", "attn_output"}) != 1 or not {"ffn_down_exps", "ffn_down_shexp"} <= kinds:
            raise ValueError(f"target layer {layer} lacks the mixer and MoE writers the fused edit projects")
    return writers


def _rank_one(site, a_tensor, b_tensor, target) -> None:
    """Rank 1 at ``site``, with lora_a/lora_b shapes matching the target writer (NumPy order)."""
    shape = target.shape
    if site == EMBEDDING:                     # get_rows(lora_a, tokens): one scalar per token
        good = len(shape) == 2 and a_tensor.shape == (shape[0], 1) and b_tensor.shape == (shape[1], 1)
    elif len(shape) == 3:                     # a stacked expert bank [E, out, in]
        good = a_tensor.shape == (shape[0], 1, shape[2]) and b_tensor.shape == (shape[0], shape[1], 1)
    else:
        good = len(shape) == 2 and a_tensor.shape == (1, shape[1]) and b_tensor.shape == (shape[0], 1)
    if not good:
        raise ValueError(f"{site}: adapter shapes {a_tensor.shape}/{b_tensor.shape} are not rank 1 for the target's "
                         f"{shape}; the fused projection admits rank-1 adapters only")


def admit(adapter_path, target_path, user_scale: float) -> ResidualEdit:
    """Validate the adapter against the target GGUF (``target_path``: its file or split entry) and return the edit."""
    from tensorfold.gguf_file import GGUFCheckpoint, _open_shard

    if (isinstance(user_scale, bool) or not isinstance(user_scale, (int, float)) or not math.isfinite(user_scale)
            or user_scale == 0):
        raise ValueError("--abliteration-scale must be a finite nonzero number")
    user_scale = float(user_scale)
    path = Path(adapter_path).expanduser().resolve(strict=True)
    # The descriptor-bound parse keeps the adapter out of the bounded target/companion inventory cache.
    adapter = GGUFCheckpoint.open(path, opener=_open_shard)
    target = GGUFCheckpoint.open(target_path)
    meta = adapter.metadata
    if meta.get("general.type") != "adapter" or meta.get("adapter.type") != "lora":
        raise ValueError(f"{path.name} is not a GGUF LoRA adapter (general.type adapter, adapter.type lora)")
    if meta.get("general.architecture") != target.metadata.get("general.architecture"):
        raise ValueError(f"{path.name} is for architecture {meta.get('general.architecture')!r}, the target is "
                         f"{target.metadata.get('general.architecture')!r}")
    alpha = meta.get("adapter.lora_alpha", 0.0)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        raise ValueError("adapter.lora_alpha must be a finite number")
    alpha = float(alpha)
    pairs: dict[str, dict[str, object]] = {}
    for name, tensor in adapter.tensors.items():
        site, dot, role = name.rpartition(".")
        if not dot or role not in ("lora_a", "lora_b"):
            raise ValueError(f"{path.name}: tensor {name} is not a lora_a/lora_b site tensor")
        if tensor.ggml_type not in _UNQUANTIZED:
            raise ValueError(f"{name}: adapter tensors must be F32, F16 or BF16")
        if role == "lora_b" and tensor.ggml_type != 0:
            raise ValueError(f"{name}: lora_b must be F32; the edit direction is checked at float32 rounding")
        pairs.setdefault(site, {})[role] = tensor
    writers = residual_writers(target)
    missing, extra = sorted(set(writers) - set(pairs)), sorted(set(pairs) - set(writers))
    if missing or extra:
        raise ValueError(f"{path.name} does not edit exactly the target's residual writers (missing {missing[:4]}"
                         f"{'...' if len(missing) > 4 else ''}, extra {extra[:4]}{'...' if len(extra) > 4 else ''}); "
                         "the fused projection requires every writer and no other site")
    hidden = writers[EMBEDDING].shape[1]
    sites = tuple(sorted(writers, key=lambda n: (n != EMBEDDING, n)))
    direction = None
    checked, unchecked = [], []
    for site in sites:
        pair = pairs[site]
        if set(pair) != {"lora_a", "lora_b"}:
            raise ValueError(f"{site}: the adapter lacks its lora_a/lora_b pair")
        _rank_one(site, pair["lora_a"], pair["lora_b"], writers[site])
        b = _values(pair["lora_b"]).reshape(-1, hidden).astype(np.float64)
        if direction is None:
            direction = b[0].copy()
            norm = float(np.linalg.norm(direction))
            if not math.isfinite(norm) or abs(norm - 1.0) > B_TOLERANCE:
                raise ValueError(f"{site}: lora_b is not a unit vector (norm {norm!r})")
        distance = float(np.sqrt(((b - direction) ** 2).sum(axis=1)).max())
        if not distance <= B_TOLERANCE:
            raise ValueError(f"{site}: lora_b differs from the edit direction (distance {distance:.3g}); the fused "
                             "projection requires one direction at every site")
        written = writers[site]
        if written.ggml_type not in _UNQUANTIZED:
            unchecked.append(site)
            continue
        a = _values(pair["lora_a"]).astype(np.float64).reshape(-1)
        weight = _values(written)
        u32 = direction.astype(np.float32)
        if site == EMBEDDING:
            predicted = -(weight @ u32)                                   # -(e_t . u) per token
        elif weight.ndim == 3:
            predicted = -np.einsum("o,eoi->ei", u32, weight)               # -(u^T W_e) per expert
        else:
            predicted = -(u32 @ weight)
        predicted = predicted.astype(np.float64).reshape(-1)
        scale = float(np.linalg.norm(predicted))
        error = float(np.linalg.norm(a - predicted)) / scale if scale > 0 else math.inf
        if not error <= A_TOLERANCE:
            raise ValueError(f"{site}: lora_a is not -(u^T W) of the target (relative error {error:.3g} > "
                             f"{A_TOLERANCE}); the adapter is not a projection of these weights")
        checked.append((site, error))
    rank = 1.0
    scale = user_scale * alpha / rank if alpha else user_scale
    u = direction.astype(np.float32)
    u.setflags(write=False)
    return ResidualEdit(u, scale, user_scale, alpha, sites, tuple(checked), tuple(unchecked), str(path))
