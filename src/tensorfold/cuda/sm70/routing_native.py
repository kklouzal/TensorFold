"""Stable SM70 expert routing with the pinned Torch softmax and FP16 boundaries."""
from functools import lru_cache
from pathlib import Path

# Selected by default: the native serial logits are bitwise the per-row FP32 GEMV reference at 1..256
# rows (tests/cuda/test_sm70_router_rows.py) and faster at every measured row count (V100, 48 layers in one
# graph: 1/5/16 rows 9.8/17.2/30.4 us vs 17.3/60.0/194 us per layer). The per-row reference remains the
# fallback for other devices, geometries and layouts. Qwen4-35B-A3B's 257 x 2048 router uses the same serial
# per-row order (four K512 tiles); there cuBLAS's per-row GEMV is split-K, so the two differ in FP32 rounding
# order (a numerical change qualified by teacher-forced KL, not bitwise), while every row stays independent of
# the call's row count.
_NATIVE_LOGITS = True
_GEOMETRIES = ((513, 2560), (257, 2048))


def supports_logits(x, weight, out):
    import torch

    if (not _NATIVE_LOGITS or not x.is_cuda or x.dtype != torch.float16 or x.ndim != 2
            or tuple(weight.shape) not in _GEOMETRIES
            or not 0 < x.shape[0] <= 256 or x.shape[1] != weight.shape[1] or x.stride(1) != 1
            or x.stride(0) < weight.shape[1]
            or weight.dtype != torch.float32 or weight.device != x.device
            or not weight.is_contiguous() or weight.data_ptr() % 512
            or out.dtype != torch.float32 or out.device != x.device or out.shape != (x.shape[0], weight.shape[0])
            or not out.is_contiguous()):
        return False
    if torch.cuda.get_device_capability(x.device) != (7, 0):
        return False
    return not (torch._C._overlaps(out, x) or torch._C._overlaps(out, weight))


def logits(x, weight, out):
    """Write qualified FP32 router sums without staging or per-row launches."""
    extension().logits(x, weight, out)
    return out


@lru_cache(maxsize=1)
def extension():
    from .provider import _native
    from .source_cache import load_extension

    prepared = _native()
    root = Path(__file__).parent
    sources = [root / "routing_bindings.cpp", root / "routing.cu"]
    header = root.parent / "kernels/tensor_contracts.cuh"
    return load_extension("tf_sm70_routing_", sources, [header], seed=prepared.__name__.encode(),
                          cuda_flags=["-O3", "--fmad=false"])


# (experts, top-k) served by the owned resident selection: Flash Next and Qwen4-35B-A3B.
OWNED_GEOMETRIES = ((512, 10), (256, 8))


def indices(logits, count, experts=512):
    import torch

    result = torch.empty((logits.shape[0], count), dtype=torch.int64, device=logits.device)
    extension().select(logits, result, experts)
    return result


def route(logits, picks, weights, experts=512):
    """Write selected int32 IDs and FP16-rounded FP32 expert/shared weights (256 or 512 experts)."""
    extension().route(logits, picks, weights, experts)


class PreparedMoESelection:
    """Resident routing callable, adopted only by actual owned static buffers."""
    def __init__(self, module, device):
        import torch
        self.module, self.device, self.route = module, torch.device(device), module.route

    def bind(self, buffers):
        import torch
        tensors = buffers.logits, buffers.pick, buffers.wts
        rows = buffers.rows
        geometry = (tensors[0].shape[-1] - 1, tensors[1].shape[-1] - 1) if all(
            type(t) is torch.Tensor and t.ndim == 2 for t in tensors[:2]) else None
        if (type(rows) is not int or not 1 <= rows <= 256 or buffers.act.dtype != torch.float16
                or geometry not in OWNED_GEOMETRIES
                or any(type(t) is not torch.Tensor or t.device != self.device or not t.is_contiguous()
                       or t.requires_grad or t.is_conj() or t.is_neg() for t in tensors)
                or tensors[0].dtype != torch.float32 or tensors[0].shape != (rows, geometry[0] + 1)
                or tensors[1].dtype != torch.int32 or tensors[1].shape != (rows, geometry[1] + 1)
                or tensors[2].dtype != torch.float32 or tensors[2].shape != tensors[1].shape):
            raise ValueError('owned selection requires static Half 512/top-10 or 256/top-8 buffers with 1..256 rows')
        spans = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors]
        if any(a < d and c < b for index, (a, b) in enumerate(spans) for c, d in spans[index + 1:]):
            raise ValueError('owned selection buffers must be disjoint')
        return _OwnedMoESelection(self, tensors)


class _OwnedMoESelection:
    def __init__(self, prepared, tensors):
        self.prepared, self.owners = prepared, tensors
        self.rows = tensors[0].shape[0]
        self.experts, self.top_k = tensors[0].shape[1] - 1, tensors[1].shape[1] - 1
        self.pointers = tuple(t.data_ptr() for t in tensors)
        # The Torch reference writes each output in two separate view operations.
        # Inference tensors have no version counter; other owners increment twice.
        self.mutations = tuple(t for t in (tensors[1], tensors[2], tensors[1], tensors[2]) if not t.is_inference())
        self.inference_outputs = tensors[1].is_inference() or tensors[2].is_inference()

    def run(self, logits, buffers, top_k, experts):
        import torch
        source, picks, weights = self.owners
        if (self.inference_outputs and not torch.is_inference_mode_enabled()
                or type(top_k) is not int or top_k != self.top_k or type(experts) is not int or experts != self.experts
                or buffers.logits is not source or buffers.pick is not picks or buffers.wts is not weights
                or type(logits) is not torch.Tensor or logits.dtype != torch.float32 or logits.ndim != 2
                or not 1 <= logits.shape[0] <= self.rows or logits.shape[1] != self.experts + 1
                or logits.device != self.prepared.device or not logits.is_contiguous()
                or logits.requires_grad or logits.is_conj() or logits.is_neg()
                or logits.data_ptr() != self.pointers[0]
                or source.data_ptr() != self.pointers[0] or source.shape != (self.rows, self.experts + 1)
                or source.dtype != torch.float32 or source.device != self.prepared.device
                or not source.is_contiguous() or source.requires_grad or source.is_conj() or source.is_neg()
                or picks.data_ptr() != self.pointers[1] or weights.data_ptr() != self.pointers[2]
                or picks.requires_grad or weights.requires_grad
                or picks.dtype != torch.int32 or weights.dtype != torch.float32
                or picks.device != self.prepared.device or weights.device != self.prepared.device
                or picks.is_conj() or picks.is_neg() or weights.is_conj() or weights.is_neg()
                or picks.shape != (self.rows, self.top_k + 1) or weights.shape != picks.shape
                or not picks.is_contiguous() or not weights.is_contiguous()):
            return False
        self.prepared.route(logits, picks[:logits.shape[0]], weights[:logits.shape[0]], self.experts)
        if self.mutations:
            torch.autograd.graph.increment_version(self.mutations)
        return True


def prepare_owned_selection(device):
    import torch
    device = torch.device(device)
    if device.type != 'cuda' or torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError('owned selection requires actual SM70 preparation')
    with torch.cuda.device(device):
        module = extension()
        module.prepare_route()
    return PreparedMoESelection(module, device)


