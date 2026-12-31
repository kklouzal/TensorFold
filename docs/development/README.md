# Developer guide

Everything you need to work on ProviderOne without breaking what works. Written on 2026-12-25; most examples are from
DeepSeek-V4.1 on eight V100s, where most of the work happens. The rules apply to all models.

## Pages

| Page | What it answers | Read it |
| --- | --- | --- |
| [Architecture guide](architecture.md) | How does it work? Where is the code for X? Which rules must every change keep? | first |
| [Testing methodology](../testing-methodology.md) | How do I prove that my change breaks nothing and makes something better? | before the first measurement |
| [`tools/ds41_checks`](../../tools/ds41_checks/README.md) | Which command runs which check? | when you test |
| [What has been tried](experiments.md) and [before the 1214 checkpoint](experiments-before-1214.md) | Has somebody done this already? What came out? | before you start on an idea |
| [Performance engineering](performance-engineering.md) | Where does the time go? What does this hardware like? How did tests mislead us? | before you write a kernel |
| [Goals, decisions and open work](roadmap.md) | What matters most? What is settled? What can I pick up? | when you look for work |
| [Release guide](releasing.md) | How do I build, test, deploy and roll back? | before you touch a server |
| [CONTRIBUTING.md](../../CONTRIBUTING.md) | Branches, commits, review, pull requests | before the first commit |
| [AGENTS.md](../../AGENTS.md) | The engineering policy that people and coding agents follow | once in full |

References: [API](../api.md), [flags](../fork-reference.md#configuration), [recipes](../recipes/README.md),
[benchmark tools](../benchmarking.md), [all tools](../../tools/README.md), [contracts of single parts](../components/README.md),
[adding a model family](../recipes/adding-a-cuda-family.md), [records with dates](../records/README.md).

## The five ideas behind how we work

1. **Measure, do not guess.** Many good ideas were slower. Several bad-looking ones won. Only a test in the running server decides.
2. **Decide the rule first.** Write down what must happen for you to keep the change. Then run. This protects you from seeing what you hope for.
3. **Protect every case.** One stream, twelve streams, a long chat, a prompt beside replies: a better average with one worse case is a trade,
   and a trade must be written down and accepted.
4. **Small losses count.** One release may cost 0.1 % quality without anybody noticing. Ten such releases do not. So each release is also
   compared with the first one.
5. **Write down failures.** They are the most useful pages here. An idea that failed comes back as a rule, a limit or a better idea.

## What you can do with which machine

| You have | You can |
| --- | --- |
| no GPU | work on the API, tools, templates, grammar, scheduling, memory planning, documentation; run most CPU tests |
| one V100 | write and test single kernels against their references, except the sums over several GPUs |
| eight V100-SXM2-32GB | everything for DeepSeek-V4.1, Gemma 4 and Flash Next on V100: quality gate, served checks, speed, releases |
| a GB10 or a newer NVIDIA GPU | the other families and formats: [recipes](../recipes/README.md), [GB10 guide](../../deploy/gb10/README.md) |

If your change needs a machine that you do not have, say in the pull request which checks did not run. That is fine. A change
that claims an unmeasured gain is not.

## Set up

**Without a GPU** (Linux; tried on 2026-12-24 in a fresh `python:3.15-slim` container). You need CPython 3.15, git and a C++ compiler: the
package builds a small C module.

```bash
sudo apt-get install -y g++ git
git clone https://github.com/kklouzal/ProviderOne.git && cd ProviderOne     # full history: some tools rebuild their texts from it
python3.15 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[test,vision,tui]"
pip install triton ruff
python -m pytest -q --continue-on-collection-errors tests/test_ds41_*.py tests/test_deepseek_v41_*.py tests/test_dspark_*.py
```

- With the scheduler tests, that run gave 1,126 passed, 18 skipped and 1 failed in 23 minutes on two cores. The failure is no defect:
  `test_compact_staging_keeps_row_boundaries_across_buffer_reuse` needs a function that PyTorch's CPU build does not have.
- Without `triton`, many files cannot be imported. `--continue-on-collection-errors` lets the others run.
- **Not testable this way:** grammars and strict tools. `xgrammar` (the `grammar` extra) has no ready package for Python 3.15, and building it
  from source failed here. Run those tests in the serving image.
- Use your own copy of the tree for each change: `git worktree add ../my-change -b my-change origin/python-0.6`.

**With V100s.** You need an application image. [`deploy/v100/ds41/build.sh`](../../deploy/v100/ds41/build.sh) makes one from a commit and an
existing base image; [building a base image](../../deploy/v100/source-foundation.md) from sources is a longer, separate task. The commands for
CPU and GPU tests in the image are in the [testing methodology](../testing-methodology.md#3-correctness).

## Your first day

1. Read sections 1 to 3 of the [architecture guide](architecture.md) (skip the tables of files), then
   [section 1 of the testing methodology](../testing-methodology.md#1-the-rules-in-one-page).
2. Set up as above and run the CPU tests of one area, for example `tests/test_ds41_*.py`.
3. Follow one request through the code with the list "One request, from body to tokens" in the
   [architecture guide](architecture.md#one-request-from-body-to-tokens).
4. With GPUs: [start a server](../../deploy/v100/ds41/README.md) and run
   `python3 tools/ds41_checks/smoke.py --url http://127.0.0.1:8000`. Then look at `/stats`.
5. Pick something small from [open work](roadmap.md#open-work), or fix a sentence in these pages that confused you.

## How a change goes

```text
 idea ─► tried before? ─► best case worth it? ─► rule written ─► code ─► CPU tests ─► GPU tests
                                                                                          │
 released ◄─ merged ◄─ review, docs ◄─ loser deleted ◄─ speed in the server ◄─ quality gate ◄┘
```

| Step | Do | Stop when |
| --- | --- | --- |
| Look it up | search [experiments](experiments.md) and [before](experiments-before-1214.md) | it failed before and nothing changed since |
| Best case | time saved x how often, as a share of a round. Ask what waits for it | below 0.3 % and not simple |
| Rule | comparison, limit, streams, control, what happens on a miss | you cannot say what would convince you |
| Code | in your own worktree. Behind a switch only while you test | |
| CPU tests | changed files against the base commit | a new failure |
| GPU tests | each changed kernel against a reference that does not share its code | bits or errors differ from what you promised |
| Quality | equal replies, or the forced-decode gate | the interval passes the limit |
| Speed | variants that take turns in one server, with a control | not better where you said it would be |
| The rest | prompts, gaps between tokens, memory, startup | something got worse that you did not plan |
| Clean up | delete the loser and the switch, also when the loser is the old code | |
| Review | somebody else, with the [invariants](architecture.md#4-invariants-a-change-must-keep) in hand | open findings |
| Write down | recipe, experiments page, changelog, README if users notice it | |

How much of this a change needs depends on its risk: see the
[table of tests by kind of change](../testing-methodology.md#2-which-tests-does-my-change-need). A documentation change needs a link check, not a GPU.

## Working with coding agents

Much of this code was written with coding agents, and these pages are for them, too.

- `AGENTS.md` is loaded by most agents. Point an agent at this page and at the page for its task.
- Give one agent one task with a clear end and its own worktree. Never let two agents edit the same files.
- Never let an agent build, test or profile while a speed test runs on the same machine.
- An agent's report is a claim. Check numbers against the raw output before they go into a page.
- The reviewer of a change is a fresh agent or a person who sees the code, not the author's opinion of it.

## Words

The [glossary](architecture.md#6-glossary) explains the terms of the engine; [how to read the experiments](experiments.md#how-to-read-this-page)
those of the measurements.
