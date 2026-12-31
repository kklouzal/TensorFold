# ModelOpt patch for Triton 3.9

One commit on top of NVIDIA ModelOpt, as an incremental Git bundle and as a readable patch. The [calibration image](../README.md)
is built from it. It ran the conversion of Gemma 4 E4B in October 2026 ([evidence](../EVIDENCE.md)).

**Why.** Triton 3.9 removed block pointers. ModelOpt's kernel for dynamic NVFP4 activations still called `tl.make_block_ptr`, so
calibration stopped in the Hessian pass. The upstream HEAD of that time had the same code. ModelOpt's alternative in CUDA-MX is no
way out: its scalar quantizer reads an uninitialized sign for zero inputs.

**What it changes.** The kernel uses masked pointer tensors instead of block pointers. The quantization helpers and the
floating-point operations are unchanged. The tests gain ragged and strided inputs, and an unrelated MX extension getter moved out
of test collection into its own test.

| File | Content |
| --- | --- |
| [modelopt-triton39.bundle](modelopt-triton39.bundle) | the commit; its branch is `providerone-triton39` |
| [modelopt-triton39.patch](modelopt-triton39.patch) | the same change to read. Generated from the commit: change the commit, not this file |
| [source.json](source.json) | upstream and fork commits, SHA256 values, signing key. Its `gpu_tests` and `status` fields are from before the tests ran |

## Rebuild the source

Compare the SHA256 values of the bundle and the patch with `source.json` first. Then, in a clone of
[NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer) that contains the base commit:

```bash
git bundle verify /absolute/path/modelopt-triton39.bundle
git fetch /absolute/path/modelopt-triton39.bundle refs/heads/providerone-triton39
git switch --detach a851b028ecbd5f843eb1fc05b93cc2d0abed0de3
```

The commit is signed with a key made for this purpose. The public key is in `source.json`; GitHub does not know it.

The wheel built from it is `0.48.0rc1.dev268+ga851b028e`. Its GPU tests and a small calibration passed. The quality of a full
model and its speed in inference are separate questions.
