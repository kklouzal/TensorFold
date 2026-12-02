# ModelOpt Triton 3.9 source candidate

This incremental Git bundle contains TensorFold's local ModelOpt compatibility
commit, based on the upstream revision in `source.json`. Its source wheel and
producer image have since been admitted and its focused GPU checks passed (see
[EVIDENCE.md](../EVIDENCE.md)); full-model quality and inference performance are not
qualified. The readable patch is generated
from that same commit; edit the canonical fork, then regenerate these artifacts.

The change replaces removed block pointers in the dynamic NVFP4 activation
kernel with masked pointer tensors. Quantization helpers and floating-point
operations are unchanged. The test change covers ragged/strided inputs and moves
an unrelated MX extension getter out of collection and into its own test body.

The original guarded GPU test reached the Hessian pass, then Triton 3.9 rejected
`tl.make_block_ptr`. Upstream HEAD still matched the pinned base. The alternative
CUDA-MX implementation was inspected but is not admitted: its scalar quantizer
reads an uninitialized sign for zero inputs. No installed or upstream code was
patched, and no NVIDIA remote was pushed.

To reconstruct the exact candidate in an upstream clone that contains the base:

```bash
git bundle verify /absolute/path/modelopt-triton39.bundle
git fetch /absolute/path/modelopt-triton39.bundle refs/heads/tensorfold-triton39
git switch --detach a851b028ecbd5f843eb1fc05b93cc2d0abed0de3
```

Verify the bundle and patch SHA256 values against `source.json` first. The commit
uses a dedicated local build-signing key; its public key is recorded there. This
is local signature verification, not a claim of GitHub-verified identity. The
private key remains outside tracked files in the fork's Git metadata.

The clean source wheel (`0.48.0rc1.dev268+ga851b028e`), compatible producer image,
focused native GPU tests and guarded synthetic calibration have since passed; see
[EVIDENCE.md](../EVIDENCE.md). Full-model quality and inference performance remain
separate requirements.
