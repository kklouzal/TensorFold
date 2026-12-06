"""Discover family packages by model_type and inspect checkpoint compatibility before allocating weights."""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from tensorfold.quantization import quantization_block


@dataclass(frozen=True)
class Family:
    model_type: str
    title: str
    module: str

    @property
    def package(self) -> ModuleType:
        return importlib.import_module(self.module)


_found: dict[str, Family] | None = None


def families() -> dict[str, Family]:
    """Every family package in this folder, by the model_type values it serves."""

    global _found
    if _found is None:
        found: dict[str, Family] = {}
        for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
            if not info.ispkg:
                continue
            module = f"{__name__}.{info.name}"
            package = importlib.import_module(module)
            for kind in getattr(package, "MODEL_TYPES", ()):
                if kind in found:
                    raise ValueError(f"model_type {kind!r} claimed by {found[kind].module} and {module}")
                found[kind] = Family(kind, str(getattr(package, "TITLE", info.name)), module)
        _found = found
    return _found


def read_config(model_dir: str | Path) -> dict[str, Any]:
    from tensorfold.checkpoint_metadata import read_config as read

    return read(model_dir)


RECIPES_URL = "https://github.com/kklouzal/TensorFold/blob/python-0.6/docs/recipes/README.md"
RUNBOOK_URL = "https://github.com/kklouzal/TensorFold/blob/python-0.6/RUNBOOK.md"
OWN_MODEL_HELP = (f"To run a model or checkpoint TensorFold has no recipe for, write one with the recipe book "
                  f"({RECIPES_URL}: adding a CUDA family on NVIDIA GPUs), and read the "
                  f"runbook first ({RUNBOOK_URL}).")
MLX_QUANT = "mlx"
EXL3_QUANT = "exl3"
EXL3_VARIANT_ANY = "any"          # a family declaring EXL3_VARIANT = EXL3_VARIANT_ANY reads every codebook and width


def quant_method(config: dict[str, Any]) -> str | None:
    """Return the storage format: mlx for affine quantization, mlx-<mode> for other MLX modes, quant_method otherwise, or None."""

    found = quantization_block(config)
    if found is None:
        return None
    method = found.get("quant_method")
    if method:
        return str(method).lower()
    if "bits" in found:
        mode = str(found.get("mode") or "affine").lower()
        return MLX_QUANT if mode == "affine" else f"{MLX_QUANT}-{mode}"
    return None


def quantization(config: dict[str, Any]) -> tuple[int | None, int | None]:
    """(bits, group size) of MLX affine-quantized weights; (None, None) for any other format or none."""

    found = quantization_block(config)
    if found is None or quant_method(config) != MLX_QUANT:
        return None, None
    return int(found["bits"]), int(found.get("group_size", 64))


MLX_MODE_DEFAULTS = {"affine": (64, 4), "mxfp4": (32, 4), "nvfp4": (16, 4), "mxfp8": (32, 8)}   # to_quantized's


def layer_quantization(config: dict[str, Any]) -> dict[str, tuple[int, int, str]]:
    """config.json's per-layer MLX entries: path -> (bits, group size, mode), a missing key at MLX's mode default."""

    found = quantization_block(config) or {}
    layers = {}
    for path, entry in found.items():
        if isinstance(entry, dict) and entry:
            mode = str(entry.get("mode") or "affine").lower()
            group, bits = MLX_MODE_DEFAULTS.get(mode, (64, 4))
            layers[path] = (int(entry.get("bits") or bits), int(entry.get("group_size") or group), mode)
    return layers


def describe_quantization(config: dict[str, Any]) -> str:
    method = quant_method(config)
    if method is None:
        return "none (unquantized weights)"
    if method == MLX_QUANT:
        bits, group = quantization(config)
        return f"MLX {bits}-bit, groups of {group}"
    block = quantization_block(config) or {}
    bits, algo = block.get("bits"), block.get("quant_algo") or block.get("format")    # ModelOpt / compressed-tensors
    return f"{method}" + (f" {algo}" if algo else "") + (f" ({bits}-bit)" if bits else "")


def readable_quants(family: Family, backend: str = "cuda") -> tuple[str | None, ...]:
    """Return the family's supported CUDA checkpoint formats."""

    if backend != "cuda":
        raise ValueError(f"unsupported serving backend {backend!r}; use CUDA")
    declared = getattr(family.package, "QUANT_METHODS", {}) or {}
    return tuple(declared.get("cuda", (MLX_QUANT,)))


def require_readable(family: Family, config: dict[str, Any], backend: str = "cuda") -> None:
    """Reject unsupported storage formats or MLX quantization dimensions before downloading weights."""

    method = quant_method(config)
    where = "NVIDIA GPUs (CUDA)"
    tested = ", ".join(getattr(family.package, "MODELS", ())) or "none listed"
    accepted = readable_quants(family, backend)
    if method not in accepted:
        names = {None: "unquantized weights", MLX_QUANT: "MLX-quantized weights"}
        reads = " or ".join(names.get(m, str(m)) for m in accepted)
        raise ValueError(f"{family.title} on {where} does not read this checkpoint's weights "
                         f"({describe_quantization(config)}); it reads {reads}. Tested checkpoints: {tested}. "
                         f"{OWN_MODEL_HELP}")
    if method in ("modelopt", "compressed-tensors"):
        # NVFP4 / FP8 / MXFP8 weights: the config's schemes here, each linear's tensors by the loader
        from tensorfold.cuda.nvfp4 import format as nvfp4_format

        nvfp4_format.require_config(config, where=where, tested=tested, help=OWN_MODEL_HELP)
    if method == EXL3_QUANT and getattr(family.package, "EXL3_VARIANT", None) == EXL3_VARIANT_ANY:
        # every EXL3 codebook and width: the config is checked here, the tensors by the loader's scan
        from tensorfold.cuda.exl3 import format as exl3_format

        exl3_format.require_config(config, where=where, tested=tested, help=OWN_MODEL_HELP)
    metadata_check = getattr(family.package, "check_metadata", None)
    if metadata_check is not None:
        metadata_check(config, backend)
    check = getattr(family.package, "check_quantization", None)
    if method == MLX_QUANT and check is not None:
        check(config, backend)                   # the family reads its own affine widths, groups and mixed layers
        return
    expected = getattr(family.package, "CUDA_QUANTIZATION", None)
    if expected is not None and method == MLX_QUANT and quantization(config) != tuple(expected):
        bits, group = expected
        raise ValueError(f"{family.title}'s CUDA kernels read MLX {bits}-bit weights in groups of {group}; this "
                         f"checkpoint has {describe_quantization(config)}. Tested checkpoints: {tested}. "
                         f"{OWN_MODEL_HELP}")


def model_type(model_dir: str | Path) -> str:
    config = read_config(model_dir)
    return str(config.get("model_type") or config.get("text_config", {}).get("model_type") or "")


def detect(model_dir: str | Path) -> Family:
    kind = model_type(model_dir)
    family = families().get(kind)
    if family is None:
        raise ValueError(f"TensorFold has no recipe for model_type {kind!r} yet (it has: "
                         f"{', '.join(sorted(families()))}; `tensorfold models` lists the tested checkpoints). "
                         f"{OWN_MODEL_HELP}")
    return family
