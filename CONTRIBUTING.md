# Contributing to ProviderOne

The maintained fork is `https://github.com/kklouzal/ProviderOne`, on
`python-0.6`; upstream is `https://github.com/ashhart/TensorFold`.

| You want to | Read |
| --- | --- |
| start developing | the [developer guide](docs/development/README.md): setup, first day, where things are |
| understand the code | the [architecture guide](docs/development/architecture.md) |
| know how a change is tested | the [testing methodology](docs/testing-methodology.md) |
| try a speed or memory idea | [what was tried since the 1214 checkpoint](docs/development/experiments.md) and [before it](docs/development/experiments-before-1214.md) |
| find open work and settled decisions | [goals, decisions and open work](docs/development/roadmap.md) |
| build, release or roll back | the [release guide](docs/development/releasing.md) |

## The short version

1. Branch from `python-0.6`, in your own worktree.
2. Read the affected code, its callers and its guide. Read what was tried before.
3. Implement the change completely. Then write the tests that its risk needs.
4. Write the pass rule of every measurement down **before** you run it.
5. Prove that nothing got worse: correctness, output quality, decode speed, prompt speed and waiting times, memory.
   The [testing methodology](docs/testing-methodology.md) says which of these your change needs.
6. Remove the losing version. No dead switches, no second path "just in case".
7. Update the documentation in the same change.
8. Have it reviewed by somebody who did not write it.
9. Open a pull request against `python-0.6` that says what was measured and what was not.

There is no automatic test run on GitHub. What you do not test, nobody tests.

## Workflow

**Branch and worktree.** One worktree for each task keeps a running test safe from your next edit:

```bash
git fetch origin
git worktree add ../providerone-my-change -b my-change origin/python-0.6
```

- Never edit the source that a running test uses. Test arms run from a commit or an image, not from a folder in use.
- Leave unrelated changes in a working tree alone. Do not revert, stash or reset work that is not yours.
- Do not push to `python-0.6` directly, do not force-push, and do not rewrite shared history.

**Commits.** Small, complete steps. The subject names the area and the effect, not the activity:
`DeepSeek-V4.1 router: softplus through log1p on every path`. The body says why, and what was measured.

**Pull requests.** The [template](.github/pull_request_template.md) asks for the change, the checks and the open points. For a
change of speed or quality, give a table with before, after and the uncertainty, the hardware and its power limit, and the
result of every check that ran, the bad ones included. Merge with a merge commit, so that measured commits keep their identity.

**Ledger.** Keep a log of a longer task: goal, commands, versions, results, failures, decisions, what is still open. Write it while you
work. `task-artifacts/` is ignored by Git and by image builds. See
[evidence and ledgers](docs/testing-methodology.md#12-evidence-and-ledgers).

**Nothing private in the repository.** It is public. No host names, home paths, addresses, keys, user prompts or replies. Test data is
synthetic or public text. Check your diff for them before you push.

## Review

Every change that can break something gets one independent review before it is merged. The reviewer may be a person or an
agent, but not the author.

- The reviewer reads `AGENTS.md`, the changed code, its callers, and everything that shares its data, memory or synchronization.
- They look for wrong results, broken invariants, unsafe lifetimes, missing failure paths, dead or duplicate code, stale
  documentation, and claims that the evidence does not carry.
- They fix what they find, or write it down with a reason. A list of remarks alone is not a fix.
- A fix never weakens a test, a limit or a contract. A simpler version of a fast path needs a measurement.
- After the review, run again every check that the fixes could affect.

For DeepSeek-V4.1, the [invariants](docs/development/architecture.md#4-invariants-a-change-must-keep) are the first thing to check.

## Setup and checks

The project requires CPython 3.15 (3.15.2 is the supported runtime). A local editable installation is
`python -m pip install -e '.[test]'`. This does not provide a CUDA compiler and does not reproduce the locked dependencies of the
images. GPU code is built, tested and measured in the pinned native Linux ARM64 or AMD64 container of the affected hardware; each
[deployment guide](docs/README.md) names it. The [developer guide](docs/development/README.md#set-up) shows the commands.

Run the checks that belong to the change from the repository root. These cover the deployment contracts:

```bash
python -m pytest tests/test_deployment_pins.py tests/test_verification_public_permissions.py -q
python -m ruff check CHANGED_PYTHON_FILES
git diff --check
```

- Ruff is a separate development tool.
- Follow the [testing methodology](docs/testing-methodology.md) for every change. DeepSeek-V4.1 on eight V100s uses the
  [production matrix through C16](docs/benchmarking.md#deepseek-v41-production-matrix); GB10 has its own
  [CPU and GPU commands](deploy/gb10/README.md) in the separate `verification` Docker target.
- Test changed boundaries and failure paths as well as normal execution. Numerical and concurrency changes need independent
  oracles, the affected models and formats, and a run on the real hardware.
- Measure performance with identical quality settings. An import that works or a kernel timed alone does not replace the affected
  full-model check.

Regenerate dependency locks through `deploy/gb10/lock_dependencies.py` from a
recorded matching-platform resolver report. Keep wheel hashes, architecture,
CUDA/PyTorch/Triton pins, and cache identity coherent. Never edit generated
locks or installed/vendor dependencies to make validation pass.

## Design documents

The five files in [`ProviderOne Implementation Docs/`](ProviderOne%20Implementation%20Docs/ProviderOne_V100_Adaptive_Inference_Design.md) are the
long-term design. Read Section 1 and the contracts that your change touches.

- There is one copy. Do not add a second full design, a generated mirror, or a separate API for each device.
- Its delivery order and speed targets were written for Qwen3.8 Flash Next (SC117), whose work is paused. For DeepSeek-V4.1 the
  [goals and decisions](docs/development/roadmap.md) apply. The [status map](docs/records/providerone-implementation-status.md) shows what had been built
  by November 2026.
- The file of experimental candidates is a list of ideas, not proof that something exists and not permission to skip a check.
- "Requested", "implemented", "qualified" and "in use" are four different things. Say which one you mean. Code that loads, a CPU test or
  another machine's result does not qualify the target.

## Documentation and evidence

- **Update `README.md` in the same change** when capabilities, supported models or hardware, flags, defaults, build or deployment commands,
  measured performance or validation status change. Update the help text, the recipe, the API page and the deployment guide with it.
- [Where a new page belongs](docs/README.md#where-a-new-page-belongs). Guides describe the present; anything with a date is a record.
- Examples must run as written: check them against the parser and against a supported combination of model and hardware.
- A performance claim names the model revision, hardware, runtime versions, context, streams, cache state, workload, order of the runs
  and uncertainty.
- Keep checks of the source, synthetic tests and full-model results apart. Write down what did not run. A result of an earlier image does not
  qualify a later one.
- Do not rename or edit old evidence. Keep the names, sources and images it was recorded with.
- Tests must work from a fresh checkout, without anybody's `task-artifacts/`.

## Pulling upstream changes

Upstream's `python-0.6` is merged through a branch that can be reviewed. Upstream's `main` is a different engine, written in Zig.

```bash
git remote add upstream https://github.com/ashhart/TensorFold.git     # once
git fetch origin upstream
git worktree add ../providerone-upstream -b integrate-upstream-YYYYMMDD origin/python-0.6
cd ../providerone-upstream
git merge upstream/python-0.6
```

- A merge without conflicts proves nothing. Read the merged callers, tests and generated files.
- Resolve conflicts for this fork's current contracts, and keep its measured choices and independent references.
- Keep the authors and license notices of upstream work.
- Run the affected checks, then open a pull request. Servers get the change through a new image, never through edits in a container.
- Before you delete a branch that holds unmerged work, merge its tip into `archive/deepseek-experiments` (nothing from that branch goes
  back) and add its name to `docs/experiment-archive-manifest.tsv` there.
