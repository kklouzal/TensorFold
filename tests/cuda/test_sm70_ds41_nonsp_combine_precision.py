"""One-device attribution of the stock grouped MoE's local FP16 emission.

This diagnostic replays checkpoint carrier slices through the serving lattice
operators. Inputs and routes are synthetic. The comparison of lane counts is
a fixed-order CPU fold over one common expert group, without shared experts or
NCCL. Neither comparison measures served perplexity or VRAM.
"""

import hashlib
import json

import numpy as np
import pytest
import torch

from test_sm70_ds41_lattice_moe import routes
from test_sm70_onecat_ds41 import BYTES, MODEL, bank, checkpoint

TOP = 6
HIDDEN = 5120
INTERMEDIATE = 2304
SP_MIN = 1024
# These experts lie in a single EP group whichever width partitions the same logical order.
EXPERTS = (192, 193, 194, 195, 236, 237, 238, 239)
CASES = ((16, 240), (17, 249), (29, 250))


def ordered_route_sum(down, inverse):
    """Independent FP32 addition in original top-k slot order, with inactive rows skipped."""
    assert down.device.type == inverse.device.type == "cpu"
    assert down.dtype == torch.float16 and torch.isfinite(down).all()
    rows = inverse.view(-1, TOP)
    assert torch.all((rows >= 0) & (rows < inverse.numel()))
    assert len(down) <= inverse.numel()
    out = torch.zeros(len(rows), down.shape[1], dtype=torch.float32)
    for field in rows.unbind(1):
        live = field < len(down)
        out[live] += down[field[live].long()].float()
    return out


def pad_routes(inverse, valid, tokens):
    """The existing FP32 emitter admits 1,024 rows. Only its active short prefix has live routes."""
    assert 0 < tokens < SP_MIN and inverse.numel() == tokens * TOP
    assert 0 <= valid <= inverse.numel() and inverse.dtype == torch.int32
    result = torch.full((SP_MIN * TOP,), valid, dtype=torch.int32, device=inverse.device)
    result[:inverse.numel()].copy_(inverse)
    return result


def join_gate_up_slices(projections):
    """Join shards in logical channel order, keeping each native (gate, up) pair together."""
    return torch.cat([part.reshape(-1, 2) for part in projections], dim=0).flatten()


def first_difference(first, second):
    assert first.shape == second.shape
    delta = first.float() - second.float()
    where = torch.nonzero(delta != 0, as_tuple=False)
    at = tuple(where[0].tolist()) if len(where) else None
    return {"different_elements": len(where), "max_abs": delta.abs().max().item(),
            "first_index": at, "first_values": None if at is None else [first[at].item(), second[at].item()]}


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


class LaneRecorder:
    """Call the pinned native stages, then read only the device-ordered live rows."""

    def __init__(self, extension):
        self.extension = extension
        self.probe = self.result = None

    def __getattr__(self, name):
        return getattr(self.extension, name)

    def swiglu(self, proj, weights, order, valid, hidden, limit):
        self.extension.swiglu(proj, weights, order, valid, hidden, limit)
        assert self.probe is None and valid.item() > 0
        # Record the same first expert-sorted route across lane widths, before local emission.
        self.probe = (order[0].item(), proj[0].cpu(), hidden[0].cpu())

    def combine(self, down, inverse, valid, out, top):
        assert self.result is None and top == TOP
        self.extension.combine(down, inverse, valid, out, top)
        rows = out.shape[0]
        count = valid.item()
        assert 0 <= count <= down.shape[0]
        reference = ordered_route_sum(down[:count].cpu(), inverse.cpu())
        padded_down = torch.empty(SP_MIN * TOP, HIDDEN, dtype=torch.float16, device=down.device)
        padded_down[:count].copy_(down[:count])
        padded_out = torch.empty(SP_MIN, HIDDEN, dtype=torch.float32, device=down.device)
        self.extension.combine_fp32_sp(padded_down, pad_routes(inverse, count, rows), valid, padded_out)
        exact = padded_out[:rows].cpu()
        stock = out.cpu()
        assert torch.equal(exact.view(torch.int32), reference.view(torch.int32))
        assert torch.equal(stock.view(torch.int16), exact.half().view(torch.int16))
        assert not padded_out[rows:].count_nonzero().item()
        self.result = stock, exact


def lane_carriers(raw, lane, width, down_kind):
    start = lane * width
    first, left = divmod(start, 256)
    blocks = -(-(left + width) // 256)
    size = BYTES[down_kind]
    gate, up, down = raw
    parts = gate[:, start:start + width], up[:, start:start + width], down[:, :, first * size:(first + blocks) * size]
    return [torch.from_numpy(np.ascontiguousarray(part)).cuda() for part in parts], left


def test_ordered_route_sum_and_short_padding_preserve_live_rows():
    down = torch.tensor([[1.0], [2.0 ** -11], [65504.0], [2.0 ** -24], [-65504.0]], dtype=torch.float16)
    indices = torch.tensor([0, 5, 1, 6, 7, 8, 2, 9, 3, 10, 4, 11], dtype=torch.int32)
    value = ordered_route_sum(down, indices)
    assert value[:, 0].tolist() == [1.0 + 2.0 ** -11, 0.0]
    assert value[:, 0].half().tolist() == [1.0, 0.0]
    padded = pad_routes(indices, len(down), 2)
    assert padded.shape == (SP_MIN * TOP,) and torch.equal(padded[:12], indices)
    assert torch.all(padded[12:] == len(down))
    assert first_difference(value.half(), value)["first_index"] == (0, 0)
    # The pinned SwiGLU reads gate at 2*c and up at 2*c + 1 in each shard.
    projection = torch.tensor([101.0, 201.0, 102.0, 202.0, 103.0, 203.0, 104.0, 204.0])
    for etp in (1, 2, 4):
        assert torch.equal(join_gate_up_slices(projection.chunk(etp)), projection)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0)
                    or not MODEL.is_file(), reason="SM70 with the DeepSeek-V4.1 GGUF")
@pytest.mark.parametrize(("down_kind", "rows"), CASES)
@torch.inference_mode()
def test_nonsp_grouped_route_combine_emission_precision(monkeypatch, down_kind, rows):
    from tensorfold.cuda.sm70 import ds41_lattice_moe as lattice

    tensors = checkpoint().tensors
    layer = next(name.removesuffix("ffn_down_exps.weight") for name in sorted(tensors)
                 if name.endswith("ffn_down_exps.weight") and tensors[name].ggml_type == down_kind)
    weights = [tensors[layer + f"ffn_{part}_exps.weight"] for part in ("gate", "up", "down")]
    gate_kind = weights[0].ggml_type
    assert weights[1].ggml_type == gate_kind
    assert [item.shape for item in weights] == [(384, INTERMEDIATE, HIDDEN)] * 2 + [(384, HIDDEN, INTERMEDIATE)]
    raw = [bank(item)[list(EXPERTS)] for item in weights]
    extension = lattice.extension()
    seed = 4200 + down_kind
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=generator).half().cuda()
    ids, probabilities = routes(rows, len(EXPERTS), generator)
    ids[:TOP + 1] = torch.arange(TOP, dtype=ids.dtype, device=x.device)
    probabilities[:TOP + 1] = 0
    for count in range(1, TOP + 1):
        probabilities[count, :count] = 1 / count
    ids = torch.where(probabilities != 0, ids, 0)

    scoped = {}
    report = {"layer": layer, "gate_kind": gate_kind, "down_kind": down_kind, "rows": rows, "seed": seed,
              "global_experts": EXPERTS, "hidden_input_sha256": sha(x.cpu()), "route_ids_sha256": sha(ids.cpu()),
              "probabilities_sha256": sha(probabilities.cpu()), "lanes": {}}
    for etp in (4, 2, 1):
        width = INTERMEDIATE // etp
        workspace = lattice.Workspace(x.device, tile=len(EXPERTS), intermediate=width)
        gate_up, hidden, local = [], [], []
        total_stock = torch.zeros(rows, HIDDEN, dtype=torch.float32)
        total_exact = torch.zeros_like(total_stock)
        for lane in range(etp):
            banks, left = lane_carriers(raw, lane, width, down_kind)
            recorder = LaneRecorder(extension)
            with monkeypatch.context() as patch:
                patch.setattr(lattice, "extension", lambda: recorder)
                stock = lattice.experts(x, ids, probabilities, *banks, gate_kind, down_kind, left, workspace)
                assert torch.equal(stock.cpu(), recorder.result[0])
            route, projection, activation = recorder.probe
            gate_up.append(projection)
            hidden.append(activation)
            local_stock, local_exact = recorder.result
            total_stock.add_(local_stock.float())
            total_exact.add_(local_exact)
            local.append({"physical_rank": 4 + lane, "width": width, "left": left, "first_route": route,
                          "stock_sha256": sha(local_stock), "fp32_sha256": sha(local_exact),
                          "emission_difference": first_difference(local_stock, local_exact)})
            del banks, recorder, stock
        workspace.check()
        assert {item["first_route"] for item in local} == {local[0]["first_route"]}
        if scoped:
            assert local[0]["first_route"] == scoped[4][0]
        scoped[etp] = (local[0]["first_route"], join_gate_up_slices(gate_up), torch.cat(hidden), total_stock, total_exact)
        report["lanes"][etp] = {"local": local, "lane_fold_then_half": first_difference(
            total_stock.half(), total_exact.half())}
        del workspace
    report["vs_etp4"] = {etp: {name: first_difference(scoped[4][i], scoped[etp][i])
                              for i, name in enumerate(("gate_up_probe", "swiglu_probe", "stock_fp32_lane_fold",
                                                        "fp32_local_lane_fold"), start=1)}
                         for etp in (2, 1)}
    print("DS41_NONSP_COMBINE " + json.dumps(report, sort_keys=True, allow_nan=False))
