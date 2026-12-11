"""The fused abliteration edit at run time: y <- y - s u (u . y) on each residual writer's output (``abliteration``).

``DeviceEdit`` holds the direction ``u`` (FP32, on the weights' device) and the effective scale ``s``. The forward
(``forward.py``) applies it in place, before any hyper-connection write-back reads the branch, to:

* the token embedding rows (``_embed``: every copy of a row; the target trunk's and the MTP head's lookups),
* each main decoder layer's attention or DeltaNet output (``_out_proj``),
* each main decoder layer's MoE output, every slot (routed experts and the shared expert) or, under tensor
  parallelism, this rank's FP32 partial before the reduction (``_moe_pending``),
* each n-gram (PLE) layer's value projection (``ple_block``, ``_merged_ple``).

P = I - s u u^T is linear, so projecting slots before their weighted sum, or rank partials and K slices before their
sum, equals projecting the sum (up to FP32 rounding). The MTP layer's own writers are not sites. Weights without an
edit (``Weights.edit is None``) launch nothing here.

The CUDA kernel (``residual_edit.cu``) treats each row alone (FP32 dot product in a fixed order, one rounding to the
stored dtype), is allocation-free and capturable; ``bind`` builds it before any graph capture. CPU tensors take
``reference`` (the same operation order in FP32).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _extension():
    from tensorfold.cuda.build import load

    here = Path(__file__).parent
    return load("tensorfold_qwen4_exp_residual_edit_v1", [str(here / "residual_edit.cu")], need=(7, 0),
                extra_cuda_cflags=["-O3", "--fmad=false"], verbose=False)


def reference(y: torch.Tensor, u: torch.Tensor, scale: float) -> torch.Tensor:
    """The projection in FP32 on any device, rounded once to ``y``'s dtype (in place)."""
    x = y.float()
    c = (x @ u.float()) * scale
    y.copy_(x - c[..., None] * u.float())
    return y


def project(y: torch.Tensor, u: torch.Tensor, scale: float) -> torch.Tensor:
    """Project every row of ``y`` (last dimension = u's width) in place."""
    if not y.is_cuda:
        return reference(y, u, scale)
    _extension().project(y.view(-1, y.shape[-1]) if y.dim() != 2 else y, u, float(scale))
    return y


class DeviceEdit:
    """An admitted ``abliteration.ResidualEdit`` bound to one device."""

    __slots__ = ("direction", "identity", "scale")

    def __init__(self, direction: torch.Tensor, scale: float, identity: dict) -> None:
        self.direction, self.scale, self.identity = direction, float(scale), dict(identity)

    def __call__(self, y: torch.Tensor) -> torch.Tensor:
        return project(y, self.direction, self.scale)


def check_structure(edit, w) -> None:
    """Refuse loaded weights whose residual writers differ from the edit's sites (the fused points must be exactly
    the adapter's): hidden width, main layer count, per layer its mixer kind and n-gram branch."""
    c = w.cfg
    if edit.direction.shape != (c.hidden,):
        raise ValueError(f"the abliteration direction has {edit.direction.shape[0]} values; the model's hidden width "
                         f"is {c.hidden}")
    stage = w.meta.get("pipeline_stage") if isinstance(getattr(w, "meta", None), dict) else None
    layers = [layer.index for layer in w.layers]
    expected = sorted({int(site.split(".")[1]) for site in edit.sites if site.startswith("blk.")})
    if stage is None and layers != expected:
        raise ValueError(f"the abliteration adapter edits layers {expected[0]}..{expected[-1]}; the model runs "
                         f"{len(layers)} decoder layers")
    for layer in w.layers:
        kinds = edit.layer_kinds(layer.index)
        mixer = "ssm_out" if layer.linear else "attn_output"
        wanted = {mixer, "ffn_down_exps", "ffn_down_shexp"} | ({"ple_value"} if layer.ple is not None else set())
        if kinds != wanted:
            raise ValueError(f"layer {layer.index}: the adapter edits {sorted(kinds)}, the model's writers are "
                             f"{sorted(wanted)}")


def bind(edit, w) -> DeviceEdit:
    """Check ``w`` against the admitted edit, place u on its device and build the kernel before any capture."""
    check_structure(edit, w)
    direction = torch.tensor(edit.direction, dtype=torch.float32, device=w.device)
    if direction.is_cuda:
        _extension()
    return DeviceEdit(direction, edit.scale, edit.identity)
