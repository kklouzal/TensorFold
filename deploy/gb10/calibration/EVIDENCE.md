# ModelOpt calibration: what ran, October 2026

The [ModelOpt calibration image](README.md) on a GB10 (SM 12.1): how it was built, its tests, and the conversion of Gemma 4 E4B
from BF16 to mixed NVFP4. Outcome: the conversion with 1,024 samples finished, the model ran and was served for a short time from
2026-11-01 ([recipe](../../../docs/recipes/gemma-4-e4b.md)); a comparison of its quality with BF16 on held-out data is not
recorded here. Newest results first. "Pending" and "remains" mean the date of the entry. "Root", "D13" and "D14" are the roles of
the operator and two reviewers.

## Development-source full conversion and runtime checkpoint

The corrected experimental coordinator completed both 1,024-batch calibration
passes and all 258 Local-Hessian weight refinements, then finalized the mixed
E4B export with 2,904 tensor identities. Its 258 active text attention/MLP
projections use NVFP4 W4A4; all 1,872 retained BF16 tensors were independently
matched byte for byte against the source (8,211,880,916 bytes per tree), including
media, tables and the 54 retained unused shared-KV tensors. Source assets and
native config semantics were preserved. This is a derived experimental model;
it does not establish equivalence to the original BF16 output distribution.
The public CLI remains planning-only; these results do not add a public
conversion command or publish a model artifact.

Subsequent protected GB10 SM121 source-mounted execution used the original
serving SDK image
`sha256:2a772b064f593ae9a4436562c4c26ceaa60cec55709992cbf966b74b16bc649c`
without ModelOpt installed. The worktree was based on `88277fb5` with additional
uncommitted BF16 integration and unselected optimization candidates, including
P01 scalar preparation. Recorded runtime-source identities, rather than that
Git revision alone, identify the exercised implementation. No installed-wheel,
committed-only, or live E4B serving qualification is implied.

The actual packed target and unchanged BF16 Google assistant passed these
bounded integration checks:

- Bitwise-identical target logits and effective target probabilities at
  verification widths 1–8 for the tested positions 25, 511, 512 and 513 in a
  4,096-token context, and 4,095, 4,096 and 4,097 in an 8,192-token context.
- Rollback acceptance counts 0–8 at the exercised longer boundaries, with
  committed cache/state consistency checked independently.
- Exact native-assistant six- and seven-step comparisons using the actual
  target hidden/shared-KV state.
- Greedy serial/drafted token identity, same-configuration seeded sampled cache
  replay and callback-stop behavior in the exercised requests.

Effective-probability checks used top-k 50 at widths 1–8 and full support at
widths 1 and 8; they do not cover every sampling configuration. Fixed-budget
32-token generation/replay used depth seven; callback/recovery checks used an
eight-token budget and stopped the callback request after its first token.
These checks used `stop_eos=False`, so they are not production-EOS, default-depth
or API qualification. Separate real-EOS timing screens remain exploratory,
not qualified performance evidence.

These are checks at recorded inputs and positions, not universal row-invariance
or full-context proofs. Short direct-Engine performance screens are exploratory;
no comparative winner or shipping setting has been selected. Final held-out
quality acceptance, quantized native 131,072-token capacity, multimodal input
quality, HTTP/client behavior and an immutable installed-image deployment remain
separate gates. Processor availability and BF16 media preservation alone do not
qualify multimodal execution. The live E2B baseline remains unchanged.

## Historical producer bootstrap and conversion diagnostics

Historical verified stage: owned runtime fork `a851b028` produced wheel
`0.48.0rc1.dev268+ga851b028e`, SHA256
`1c99f1a5b0109104a97bdebefcc78fa496ea5a1b59d3d71ef1498759490723db`.
Producer image
`sha256:d6b54ef6eb5f8e98d29ad4e2f733a04b23285c170e02e30b0dc58de648aff86d`
passed CPU API, dependency, namespace, seal and original-provider admission.
On GB10 SM121, its guarded synthetic Local-Hessian calibration passed four
batches and 64 activation rows per pass, including the native Hessian weight sweep and
the receipt-bound FP8 helper. This establishes that small execution path,
not full-model calibration, quality, throughput or peak-memory qualification.

The focused native GPU regression attempt collected all 39 cases: 36 passed
and three new ragged-layout cases failed their static-versus-dynamic comparison.
A subsequent guarded diagnostic completed all 12 combinations of two input
generator precisions, three output precisions and two ragged shapes. Dynamic
results were bitwise identical across contiguous, padded, singleton-row and
three tile layouts, and both paths matched their respective adopted helpers.
The mismatch was isolated to a one-ULP block-scale difference crossing an FP4
rounding boundary, rather than an addressing discrepancy. The original failure
and complete diagnostic remain retained in the host task ledger.

Local test-only fork checkpoint `f8a02ef4` corrects that new test's false
cross-path equivalence assumption. It compares independently gathered aligned
1-by-16 blocks using the same dynamic quantizer and global scale, with exact
equality and explicit FP32/BF16 generators. All production bytes and earlier
tests remain unchanged. The corrected 39-case native GPU rerun passed on test
image `a0b914aa`, with no skipped, retried or expected-failure cases; outer
producer, original-provider, resource-guard and retirement checks also passed.
The run took 1.43 seconds inside pytest, which is a regression-test duration,
not an inference performance result. The runtime producer remains pinned to
`a851b028`. At that checkpoint the initial 64-sample artifact below was a conversion
diagnostic; no final 1,024-sample artifact or quantized E4B serving/performance
result existed. The later full-conversion and runtime scope is recorded above.

The first full E4B attempt completed both 1,024-batch passes and all 258
Local-Hessian weight refinements, then failed while hashing the recipe for its
receipt: raw ModelOpt block maps mix integer axes with named string attributes,
which Python's sorted JSON encoder cannot compare. No export was started and
no OOM event occurred; the E2B service was restored. The coordinator now uses
ModelOpt's public `QuantizeConfig.model_dump(mode="json")` representation and
computes its digest before loading weights. An actual D6 CPU preflight
reproduced the original failure, serialized the complete 258-projection recipe
without changing its numerical configuration, and passed final producer audits.
The corrected focused CPU suite passed 254 checks. A short 64-sample conversion
diagnostic precedes another full 1,024-sample attempt; it is not a substitute
for final calibration or quality/performance qualification.

The 64-sample diagnostic subsequently wrote six model shards, retained the 54
unused source tensors and dropped the declared tied-head alias. Its owned
post-export check then rejected an omitted legacy config field, leaving the
stage unqualified. HF 5.17 consumes `global_head_dim` into `per_layer_config`
and normalizes the vision RoPE spelling `default` to `axial`; these translations
are not changes to the native model's effective behavior. Postprocessing now
restores missing source declarations required by ProviderOne's geometry reader,
compares both configurations through the pinned native `Gemma4Config`, and
retains canonical quantization semantics and group ordering. It removes only
the exporter's inert `.gitattributes` copy from the model artifact. A read-only
CPU preflight against the actual emitted 2,904 tensor headers passed the full
258-projection/54-unused geometry contract with corrected config held in memory;
the failed stage itself was not repaired or published. Raw BF16 payload equality,
successful finalization and consumer execution remain separate gates.

The fresh 64-sample v3 conversion passed producer, SDK, guard and retirement
checks and finalized a 2,904-tensor manifest. An independent CPU audit matched
all 1,872 preserved BF16 tensors byte for byte against the source
(8,211,880,916 payload bytes per tree), including media, tables and the 54
retained unused tensors; assets and native config semantics also matched.
The first original-SDK consumer attempt then rejected ModelOpt's packed
`.weight` name as if it were a plain BF16 parameter, before payload binding or
kernel execution. The loader now excludes validated packed-part names from
that plain-tensor check while retaining format, shape and payload validation.
The existing binding test covers both `.weight` and `.weight_packed` forms
with both unused-tensor policies; 277 focused CPU checks passed. At that loader
checkpoint actual packed execution, quality, full-context and performance
qualification were pending; later execution checks are recorded above without
transferring the remaining acceptance gates.

After that loader correction, the original serving SDK image `2a772b06`
(without ModelOpt installed) consumed all 2,904 tensor hashes and every metadata
hash exactly as recorded by the export manifest. All 258 packed projections
loaded, and a 25-token prompt, one cached decode step and a fresh full-prefix
comparison produced finite logits with the expected cache positions. Peak
Torch allocation was 10,390,502,400 bytes. This is a short execution check,
not throughput, quality, multimodal or native-context qualification. The
cached/full-prefix maximum logit difference was 6.162109375 with the same
argmax; it remains a diagnostic requiring independent comparison.

The unchanged checkpoint-kernel numerical suite subsequently passed all 13
selected GPU cases, plus its existing FP64 reference functions invoked at
E4B projection shapes `(4096,2560)` and `(2560,10240)` for both decode and
prefill. Byte-format, quantized-product and row-independence checks retained
their original tolerances. Guard and retirement checks passed under the small
2 GiB CUDA/8 GiB host profile. These primitive results do not establish the
full model's cached-prefix or speculative-verification invariance. Matched
BF16 controls and reserved-data quality measurements remain pending.

Historical verified stage: the isolated Git/build-tools image
`sha256:ee54ef39fa38f8fff5cdde2e9948d1d75bc8f5fe05f1ba428c68c5ca2fc28877`
passed its original SDK, added OS/Python seals and CPU backend smoke. The public
Setuptools backend built the clean pinned ModelOpt checkout as
`0.48.0rc1.dev267+ge352caca3`, wheel SHA256
`1e2ebe573fb81882adefb6dc257578200cc75b220e5c323ff7b2f6c522783d9b`.
This was an ARM64 CPU-only, network-isolated build with 4 GiB/no extra swap,
requested CPU affinity 0,1 and a two-CPU quota. Source tracked files remained unchanged;
the original base image ID remained unchanged. No SCM override was used.
The Git stage binds the inherited dpkg exclusion policy and permits only its
declared nonruntime documentation omissions; required files remain mandatory.
Its expanded boundary suite passed 51 controls. The failed earlier image,
which incorrectly expected excluded documentation, remains a failed result.

The real native resolver selected six additions against all unchanged baseline
versions: the source-built ModelOpt wheel, nvidia-ml-py13.615.71,
OmegaConf2.4.0, PuLP3.3.2, Ninja 1.13.2 and SciPy1.18.1. All artifacts matched
the report's SHA256 values and the addition-only manifest/lock generator passed.
The producer image
`sha256:91bc4fdbedbd7d00d212e0b8d1d713d65d2a845de3f3e40decc5c99b730033ed`
passed actual CPU quantize/export imports, all four required recipe checks,
combined dependency validation, independent seals, final namespace validation
and original provider audits. CUDA remained uninitialized; 19 mapped provider
records were verified. Git and its OS role are absent from this producer.
The first producer build failed because the owned smoke script changed
`sys.path`; the correction reuses the already activated runtime helper and
retains the namespace check. That failed result is preserved separately.
The CPU-only CUDA-runtime warning and upstream TorchScript deprecation warning
were retained; neither grants CUDA/JIT execution qualification or requires a
vendor patch. Calibration, model export, GPU and quality gates remain pending.
The FP8 scaling helper subsequently built and loaded against the same managed
SDK, using its original NVIDIA source, C++20 and SM121 code generation. Source
SHA256 is `90de92d83c61f4f36167d4a1d7928f99c41d4154b490645c2dcf1c1ddd17c8bf`;
binary SHA256 is `85b78c49d487800dfb079415358f35588e672c8e50092b3ae855ac05b349c842`.
Final role/provider/seal checks passed, CUDA stayed uninitialized, and the CPU
cgroup peaked at 3,582,009,344 bytes below its 4 GiB limit, with no OOM event.
Actual affinity was `5-9,15-19`, enforced by the pre-existing host Docker policy;
the two-CPU quota remained active. Earlier affinity values here describe requested
flags, not verified effective placement. These functional checks establish no
CPU or GPU performance gain. The first helper attempt stopped before compilation
because its cache expectation ignored the protected startup mapping; that failure
is retained. The successful attempt preserved that mapping and isolated only
the host cache backing. CUDA numerical qualification remains pending.
The historical checkpoints below retain their original validation limits.

Objective: containerized, highest-quality NVFP4 calibration preparation while
preserving the current BF16 serving/runtime foundation. This first increment
covers dependency isolation and CPU producer API admission, not calibration,
approximation quality, model export compatibility or serving selection.

Fixed inputs: ARM64 CPython 3.12 verification base
`2a772b064f593ae9a4436562c4c26ceaa60cec55709992cbf966b74b16bc649c`;
ModelOpt commit `e352caca3c36236fc15adea2627a9d42788380c4`.
Source: [pinned upstream metadata](https://github.com/NVIDIA/Model-Optimizer/blob/e352caca3c36236fc15adea2627a9d42788380c4/pyproject.toml),
[pinned import contract](https://github.com/NVIDIA/Model-Optimizer/blob/e352caca3c36236fc15adea2627a9d42788380c4/modelopt/torch/__init__.py).
Version ranges admit Torch 2.16 and Transformers 5.17; this is a necessary metadata
condition, not proof of the actual combined stack.

Chosen candidate architecture: separately sealed additive producer prefix;
original foundation guards/policies/manifests/providers remain unchanged.
D13 and D14 preliminary design reviews agree this is legitimate conditional on
concrete closure/content/provider validation. No production policy exception
or FA4-style unsealed diagnostic scope is used.

Implemented: baseline all-version constraints and distribution payload hashes;
actual native resolver report -> addition-only wheel-hash lock; fixed-point
dependency/extra validation; overlap/activation/provider checks; extension file
seal; combined public `pip check`; original managed CPU/GPU launch requirements;
zero-CUDA API smoke. Installation is offline/no-index and materializes an already
validated full solution. D13 caught and source remediation fixed a local-variable
shadow in audit; a successful-audit control was added before any execution.

Verified CPU boundary checks: `tests/test_calibration_role.py`, 11 passed in
0.08 seconds, container exit0 on the exact base above. Execution used runc,
networknone, no NVIDIA devices, memory4GiB/no swap, pids128, oom-score1000,
requested CPUs0,1 (effective placement not captured for that run), read-only
canonical source. Command after the CPU guard was
`python3 -m pytest --noconftest -o pythonpath=tests -p no:cacheprovider -q
tests/test_calibration_role.py` with plugin autoload disabled; no unrelated
conftest/plugins, Torch import, package installation, compiler or GPU workload.
AST syntax parsing of all three Python files and `git diff --check` passed.
These are boundary controls, not a successful ModelOpt import or image build.

Subsequent D13 source findings were remediated: final audits now run
independently and preserve all cleanup/primary failures; executable tools and
requirements lock join the independent seal; provider checks require actual
same-process bootstrap ownership/profile identity before and after every
consumer; ELF checks reuse installed sealed helpers without path mutation;
literal consumer arguments use run-only subparser remainder. A parser control
also prevents preparation flags from being swallowed as consumer arguments.
The expanded 16-control CPU rerun passed 0.08s/container exit0 with the same bounded
configuration. The subsequent explicit build-tools kind passed 19 controls in
0.08s/exit0; Draft's offered unused brief slot was released immediately. Full
main() CLI integration controls bring the role suite to 20; four additional
source-builder boundary controls cover pinned Git, forbidden SCM overrides,
backend-supplied wheel version/hash and unsatisfied dynamic build dependencies.
The subsequent real Python 3.12 metadata check found invalid explicit
`md.distributions(path=None)` use, then repeated identical search-path metadata.
Both were fixed with default-argument omission and deduplication of identical
resolved METADATA file origins only; distinct installations remain fatal.
All 26 controls passed 1.23s/container exit0. Full CLI control uses actual native
stdlib metadata and substitutes only expensive payload hashing. Root preserves
the failed snapshot and immutable source/test receipts. No result for an earlier
revision is represented as successor test execution.

Bootstrap source-only increment: same sealed role, explicit build-tools kind
with setuptools-scm>=8/vcs-versioning allowlist, no ModelOpt-wheel prerequisite.
Actual root resolver selects 10.3.4/2.6.0; their closure is satisfied by unchanged
baseline packaging 26.3/setuptools81. Root acquired/hash-verified both wheels.
Root pinned source archive SHA256 is
`4b8badbf8c35850b505de52a5aefeadd19e2aba6ea8d0d4e30860320a161511b`;
clean full-history checkout describes `0.48.0rc0-267-ge352caca`. The actual wheel
version remains unmeasured until root executes the public build backend.
Root prepared the concrete baseline/manifest and attempted the offline
build-tools image. Installation/audits succeeded and actual backend imports
printed setuptools81/wheel0.47/scm10.3.4; final namespace audit then rejected
duplicate wheel metadata. No image was published and no ModelOpt wheel was built.
The complete failed log and actual pre-fix role bytes are retained externally
as `build-tools-image-v1.log` and `build-tools-image-v1-role.source.txt` (0444).
The latter SHA256 is
`2d8ddfaf7005fdecb4aa7692d71b12d1fc329e9e99a5ed7f8d5f8a850ac492b3`.
Public dynamic PEP517 build requirements are
queried and checked in the build consumer; optional compiler execution is not
ruled out by import smoke. Actual source build remains root-only/network-isolated.

Remediation: capture the whole original sys.path, allow only the sealed
Setuptools vendor append, verify the five affected public build-module origins,
then restore the original list/binding before independent final audits.
An actual fresh managed-base consumer proved public wheel 0.47.0 and packaging
still load from the original application prefix; only metadata discovery also
sees vendor wheel 0.46.3. Setuptools81 __init__.py SHA256 is
`f94b531bda5d7846646222054faf51724302ab151d5482e38f6e20dea789feb7`.
All 28 controls pass3.56s/exit0 with full actual path/origin evidence in
`calibration-import-context-controls-v4.log`. Public wheel alias to vendor code,
path changes, genuine duplicate installations and cleanup failures stay fatal.
Ruff/diff checks pass; image retry/source build remain unrun for this successor.

At that namespace-fix checkpoint, the build-tools retry, source wheel and
producer closure were pending; their subsequent results are recorded above.
Producer image/API smoke subsequently passed as recorded above; actual
calibration remains pending. No agent
package installation, image build or GPU job has occurred.
No generated lock with invented versions/hashes is checked in.

Separate later gates: actual target and Google-assistant coverage, chosen
calibration corpus/method/quality contract, source/runtime export consumption,
no batch-dependent target activation scale, resource guards and full multimodal
and native-context acceptance. Optional ModelOpt CUDA/JIT operators require
explicit approved compilation/resource/provider evidence. Optional real GEMM's
TensorRT-LLM dependency is not admitted by this CPU producer role.
