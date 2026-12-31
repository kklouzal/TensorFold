"""One V100: are the sequence-parallel prompt rows' projections (Target._prompt_rows) the full-row path's bits?

For prompt row counts T >= SP_MIN and every rank's shard (target.Shard), each projection of the shard's rows is
compared with the same rows of the projection of all T rows (the former path, which gathered the 5120-wide input
first): qa_kv (the dmv13 Group's restore + cuBLAS band on random Q8_0 planes of the production shapes and the
production restore chunk) and its RMS norms, the indexer head weights (cuBLAS, each rank's [4, 5120] slice), the
ratio-1 compressor (cuBLAS FP16 [512, 5120] + RMS) and the ratio-2 compressor (Target._fp32_linear with the
forward's row count: ds41_gate.tensor_rows). cuBLAS picks kernels by shape, layout and alignment, not by values, so
random operands decide its choice; the fp16 reduced-precision setting is the engine's.

  python ds41_sp_rows_check.py [OUT.json]

Prints JSON: per projection and T, the ranks whose rows differ, the differing row count and the largest absolute
difference; ``bit_exact`` is true only when every gathered projection matched on every rank.
"""

import json
import sys

import numpy as np
import torch

TOKENS = (576, 577, 1023, 1024, 1025, 2048, 4100, 6000, 8192)
HIDDEN = 5120
EPS = 1e-20
GATHERED = ("q_norm", "kv_norm", "head", "comp1", "comp2_values", "comp2_scores")


def _q8_rows(n, k, rng):
    """Random GGUF Q8_0 rows [n, k / 32 * 34]: FP16 scale, then 32 int8 codes per block."""
    blocks = k // 32
    raw = np.empty((n, blocks, 34), np.uint8)
    scale = (rng.random((n, blocks)) * 0.004 + 0.001).astype(np.float16)
    raw[:, :, :2] = scale.view(np.uint8).reshape(n, blocks, 2)
    raw[:, :, 2:] = rng.integers(-127, 128, (n, blocks, 32), dtype=np.int8).view(np.uint8)
    return torch.from_numpy(raw.reshape(n, blocks * 34)).cuda()


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def main(out_path=None):
    from providerone.cuda.sm70 import ds41_dense, ds41_gate
    from providerone.families.deepseek_v4.cuda.kernels.index_shard import head_weights
    from providerone.families.deepseek_v4.cuda.kernels.norm import rms_norm
    from providerone.families.deepseek_v4.cuda.target import SP_MIN, Shard, Target

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False       # as engine.py sets it
    ds41_dense.prepare()
    ds41_gate.prepare()
    rng = np.random.default_rng(5)
    torch.manual_seed(5)
    members = []
    for n in (1280, 512):
        planes = ds41_dense.Planes(ds41_dense.Q8, n, HIDDEN, "cuda")
        planes.pack(_q8_rows(n, HIDDEN, rng), 8, 0)
        members.append(planes)
    qa_kv = ds41_dense.Group(members, ds41_dense.Scratch("cuda"))
    norms = {name: torch.rand(n, device="cuda") + 0.5 for name, n in
             (("q", 1280), ("kv", 512), ("comp", 512), ("attn", HIDDEN))}
    proj = (torch.randn(32, HIDDEN, device="cuda") * 0.02).half()
    comp1 = (torch.randn(512, HIDDEN, device="cuda") * 0.02).half()
    # BF16 coefficients over a few binades, so fp16_shift admits them (as the checkpoint's do: tensor_rows)
    kv2, gate2 = ((torch.randint(-127, 128, (512, HIDDEN), device="cuda") * 2.0 ** -12).bfloat16()
                  for _ in range(2))
    shifts = (ds41_gate.fp16_shift(kv2), ds41_gate.fp16_shift(gate2))
    if None in shifts:
        raise RuntimeError("the ratio-2 stand-in coefficients have no exact FP16 shift")

    def project(x, tokens, rank):
        q, kv = qa_kv(x)
        return {"q_a": q, "kv": kv, "q_norm": rms_norm(q, norms["q"], EPS), "kv_norm": rms_norm(kv, norms["kv"], EPS),
                "head": head_weights(x, proj[4 * rank:4 * rank + 4]),
                "comp1": rms_norm(torch.matmul(x, comp1.t()), norms["comp"], EPS),
                **dict(zip(("comp2_values", "comp2_scores"),
                           Target._fp32_linear(x, kv2, gate2, shifts=shifts, tokens=tokens)))}

    # attention inputs as collapse_hc(..., attn_norm) produces them: RMS-normalized FP16 rows
    x = rms_norm((torch.randn(max(TOKENS), HIDDEN, device="cuda") * 3).half(), norms["attn"], EPS)
    results, exact = {}, True
    for tokens in TOKENS:
        if tokens < SP_MIN:
            raise ValueError(f"{tokens} rows do not take the sequence-parallel path")
        rows_all = x[:tokens].contiguous()
        for rank in range(8):
            shard = Shard.of(tokens, rank, 8)
            full = {k: shard.take(v) for k, v in project(rows_all, tokens, rank).items()}
            got = project(shard.take(rows_all).contiguous(), tokens, rank)
            for name, want in full.items():
                entry = results.setdefault(name, {}).setdefault(str(tokens), {"ranks": [], "rows": 0, "max_abs": 0.0})
                differ = (_bits(got[name]) != _bits(want)).view(want.shape[0], -1).any(-1)
                if bool(differ.any()):
                    entry["ranks"].append(rank)
                    entry["rows"] += int(differ.sum())
                    entry["max_abs"] = max(entry["max_abs"], float((got[name].float() - want.float()).abs().max()))
                    exact &= name not in GATHERED
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "cuda": torch.version.cuda,
              "tokens": TOKENS, "bit_exact": exact, "results": results}
    text = json.dumps(report, indent=1)
    print(text)
    if out_path:
        with open(out_path, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
