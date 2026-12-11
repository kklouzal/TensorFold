"""Actual SM70 load of a Qwen4-35B-shaped GGUF: merged projections, Q6_K banks, embedded MTP, FP16 range."""

import numpy as np
import pytest
import torch

from gguf_fixture import tiny_model, write
from tensorfold.families.qwen4_exp.cuda.gguf_weights import load_gguf, weight_byte_plan
from tensorfold.families.qwen4_exp.gguf import decode_rows
from tensorfold.gguf_file import GGUFCheckpoint

pytestmark = pytest.mark.skipif(torch.cuda.get_device_capability() != (7, 0), reason="SM70-specific GGUF operators")


def cpu_rows(checkpoint, path, name, rows, columns):
    descriptor = checkpoint.tensors[name]
    raw = np.memmap(path, mode="r", offset=descriptor.offset, dtype=np.uint8,
                    shape=(descriptor.rows, descriptor.row_bytes))
    return decode_rows(descriptor, raw[rows])[:, columns].astype(np.float16)


def test_qwen4_shaped_load_with_embedded_mtp(tmp_path):
    path = tiny_model(tmp_path / "qwen4.gguf", layers=4, merged=True, nextn=True, expert_kind=14, indexer_top_k=2048)
    rank = 3
    weights = load_gguf(path, tp=(rank, 8), mtp=True, mtp_model_dir=path)
    try:
        assert weights.nbytes() >= weight_byte_plan(path, (rank, 8))["resident_bytes"]
        checkpoint = GGUFCheckpoint.open(path)
        values = [h % 2 * 8 + h // 2 for h in range(rank * 2, rank * 2 + 2)]
        gate_rows = [(2 * 8 + 16) * 32 + 16 * 32 + h * 32 + i for h in values for i in range(32)]
        proj = weights.layers[0].gdn.proj.parts[1].weight.cpu().numpy()
        np.testing.assert_array_equal(proj, cpu_rows(checkpoint, path, "blk.0.attn_qkv_gate.weight", gate_rows, slice(None)))
        experts = weights.layers[0].moe.experts
        assert experts.gate.ggml_type == 14
        x = torch.randn((2, 256), device="cuda", dtype=torch.float16) * .1
        picks = torch.tensor([[0, 2], [1, 2]], dtype=torch.int32, device="cuda")
        result = experts.forward(x, picks)
        assert torch.isfinite(result).all()
        gate = cpu_rows(checkpoint, path, "blk.0.ffn_gate_exps.weight",
                        [e * 640 + rank * 80 + i for e in (0,) for i in range(80)], slice(None))
        torch.testing.assert_close(experts.gate.decode()[:80].cpu(), torch.from_numpy(gate), rtol=0, atol=0)
        mtp = weights.mtp
        assert mtp is not None and weights.meta["mtp_import"]["embedded_in_target"] is True
        fc_e = cpu_rows(checkpoint, path, "blk.4.nextn.eh_proj.weight", list(range(256)), slice(0, 256))
        np.testing.assert_array_equal(mtp.fc_e.weight.cpu().numpy(), fc_e)
        assert mtp.layer.moe.experts.gate.ggml_type == 12
    finally:
        weights.meta["ple_tables"].close(lambda: torch.cuda.synchronize())


def test_bf16_projection_outside_fp16_stops_the_load(tmp_path):
    source = tiny_model(tmp_path / "source.gguf")
    checkpoint = GGUFCheckpoint.open(source)
    payload = source.read_bytes()
    tensors = []
    for t in checkpoint.tensors.values():
        data = np.frombuffer(payload[t.offset:t.offset + t.nbytes], np.uint8).copy()
        if t.name == "blk.1.indexer.q_proj.weight":   # BF16 in the fixture
            data.view("<u2")[5] = np.array([70000.0], np.float32).view(np.uint32)[0] >> 16
        tensors.append((t.name, t.shape, t.ggml_type, data))
    bad = write(tmp_path / "bad.gguf", tensors, checkpoint.metadata)
    with pytest.raises(ValueError, match="blk.1.indexer.q_proj.weight.*not finite"):
        load_gguf(bad, tp=(0, 8))
