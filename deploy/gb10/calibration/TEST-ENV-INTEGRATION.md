# GPU tests for the ModelOpt calibration image

How to run ModelOpt's own FP4 tensor-quantizer tests against the patched source, in a separate image. The [calibration
image](README.md) stays as it is: its Dockerfile, pins, package directories and SDK helpers are not changed. Only somebody who
changes the ModelOpt patch needs this page.

**Status, October 2026.** The final run passed all 39 selected GPU tests on a GB10 (image `a0b914aa`). An earlier run on image
`dd0f41f0` had 36 passes; three new tests failed because they wrongly expected two code paths to give equal results
([details](EVIDENCE.md)). One Testfp4 case with more than 2^31 elements was never run, because it does not fit the 2 GiB limit of
this setup.

## Steps

1. In the calibration image, with its original CPU interpreter,
   run `test_environment.py snapshot --pyproject SOURCE/pyproject.toml
   --producer-image sha256:ACTUAL_ID --output /work/test-baseline`.
   This validates originals, records source/config files and exact full app
   closure, and emits six upstream requirements plus old-version constraints
   with only pytest replaceable. Do not request all dev extras.
2. Run a native full pip dry-run with that requirements/constraints pair,
   acquire exact report-selected native wheels, then run `prepare --baseline
   .../baseline.json --report ... --wheels ... --output ...`. The manifest
   explicitly authorizes pytest 9.2 replacement and new required plugins, never
   a protected accelerator replacement. Coverage's exact `a1_coverage.pth`
   source/hash must be reviewed as a TEST-only startup hook before install.
3. Build the separate [test image recipe](../Dockerfile.calibration-test) from
   the admitted producer with the reviewed `test-inputs` context. Its managed
   materialization and CPU smoke commands are authoritative.

   Have somebody else review the image ID and the final seal. Materialization copies the old application site into a new venv,
   removes old pytest-owned files ONLY in that copy, installs the actual solved
   set offline, and audits old originals even on failure. No hardlinks or old
   prefix writes are used. Startup files are byte-identical copies of the
   original managed activation. The old application site is absent from the
   new interpreter, leaving one effective pytest distribution. The separate
   ModelOpt prefix is then appended under the new explicit test baseline.
4. For GPU tests preserve outer host guard/quota/profile identity and
   original `cuda_entrypoint.py` → NVIDIA → `checked-run`, selecting the new
   test interpreter as its explicit final executable:

   ```text
   ... cuda_entrypoint.py python3 -u
       /opt/providerone-test-tools/test_environment.py start --output /receipt/out/test39
       /receipt/qualified_gpu_bootstrap_v3_guarded.py RECORD OPERATOR ARGS...
   ```

   The bootstrap script, `RECORD` and `OPERATOR` belong to the person who runs the test. They set the GPU memory limit and are not
   in this repository.

   The operator runs this tool's `pytest` command after the existing bootstrap
   has installed the CUDA quota. It accepts no arbitrary pytest options/nodes;
   it selects the three affected Testfp4 methods, preserves project addopts,
   conftest/timeouts/plugins and the nox conditional coverage setting, and routes
   only cache/report outputs away from the read-only source tree.
   When `COVERAGE_PROCESS_START` is enabled, set `COVERAGE_FILE` to the exact
   output-directory `.coverage` path BEFORE the test interpreter starts, so
   upstream startup tracing never writes into the original/source tree.
   The OLD-interpreter `start` boundary verifies the sealed prefix BEFORE its
   startup hooks can execute, refuses initial `COVERAGE_PROCESS_CONFIG`, validates
   the START config against the frozen pyproject, records the actual initial
   settings, and execs the fixed new test Python/tool/run chain. CONFIG generated
   later by upstream coverage for its subprocesses is not suppressed or patched.
   Original physical-prefix audits run in their clean interpreter pre/post;
   the test namespace has its own file/catalog/provider/module-origin checks.
   Pytest's legitimate temporary source-path additions are restored before
   final namespace validation. GPU collection is not attempted in CPU smoke.

## What counts as a pass

Runtime uses native JUnit plus supported pytest collection/report hooks to
reconcile all 39 source-bound cases (27/6/6). It rejects empty/missing/duplicate
cases, skipped/failed/error/xfail/rerun outcomes, incomplete phases and XML/report
contradictions. Every native report, including an initial rerun failure, is saved
unchanged as outcome metadata; existing retry/timeout/plugin behavior still runs.
Exit0 alone is never numerical qualification. The tool executes the reviewed,
source-bound tests without rewriting their numerical assertions. Direct
root/gpu/quantization conftests are source-pinned. A test-only source revision
requires new source hashes and a matching test-app manifest even when producer
runtime bytes, resolver output and wheels are unchanged.
