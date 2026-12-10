# DeepSeek experiment archive

This branch preserves the exact tips of retired DeepSeek experiment branches.
Its first parent is `python-0.6` at `de081428`. The other parents keep the
original commits, trees, and Git history reachable. Start development from
`python-0.6` or restore a specific experiment from its original commit.

The nine PP2 branches below have their experimental patches in the canonical
PP2 experiment branch at `4118a682`. Their original commits remain available
for reproducing the isolated experiments. The setup-first D0 branch records
a separate rejected startup experiment. [Canonical PP2 source](https://github.com/kklouzal/TensorFold/commit/4118a6827bcbcd2648de99bf25dd05fb9ee8abe2)

| Original GitHub branch | Original tip | Experiment |
| --- | --- | --- |
| `codex/ds41-current-pp2-draft` | [`140c7808`](https://github.com/kklouzal/TensorFold/commit/140c7808cbb5367bf3d53b979b384114d2980127) | Pipeline draft taps and workspace ownership. |
| `codex/ds41-current-pp2-input-speculation` | [`0e911473`](https://github.com/kklouzal/TensorFold/commit/0e911473b8fbaf87fbad9bda28ad326039db80d0) | Speculative input rows and sticky device status. |
| `codex/ds41-current-pp2-spec-commit` | [`ca586f2a`](https://github.com/kklouzal/TensorFold/commit/ca586f2a19aa143d5195cc929ec23aadfad17fd6) | Speculative commit-fence status checks. |
| `codex/ds41-current-pp2-weights` | [`9a98f19c`](https://github.com/kklouzal/TensorFold/commit/9a98f19cd966a3fcb83c2cbfaf67401476b6de6e) | Current-checkpoint eager pipeline tape. |
| `codex/ds41-pp2-decode-feedback` | [`acb77b28`](https://github.com/kklouzal/TensorFold/commit/acb77b2843e1c5ca2efc4e74ee195054fede88dc) | Bounded decode feedback and donor replay. |
| `codex/ds41-pp2-native-1m-config` | [`70c0c0d5`](https://github.com/kklouzal/TensorFold/commit/70c0c0d5af651b94aa620aa9639950d089058ccc) | Native 1M geometry for the private batch witness. |
| `codex/ds41-pp2-native-batch-tokenizer-bind-20261129` | [`ef0d7338`](https://github.com/kklouzal/TensorFold/commit/ef0d733874fa5208f1ff7122dcfab657c82c317e) | Native tokenizer binding for the batch witness. |
| `codex/ds41-pp2-proposal-slot-gate-20261129` | [`46cde1d2`](https://github.com/kklouzal/TensorFold/commit/46cde1d2f5dbc6f8c21d501bd7bcdb33975d9548) | Admitted proposal pages and draft taps. |
| `codex/ds41-pp2-verify-table-bind-20261129` | [`5db12c33`](https://github.com/kklouzal/TensorFold/commit/5db12c3347fd231c5f3fb9c5cb817ededa5e22fb) | Owned-page binding for verify tables. |
| `codex/ds41-d0-setup-first-20261129` | [`98a27e37`](https://github.com/kklouzal/TensorFold/commit/98a27e374668c43967dcf62bd98f669abd0abff2) | Setup-first D0 exceeded the 896 MiB graph allowance at ETP4, ETP2, and ETP1 on eight V100s. All three attempts stopped before readiness at 1,088 MiB, and the branch was closed for that profile. |

To restore a branch, fetch this archive and use the commit ID from its link.
The commands below restore the setup-first D0 branch as an example.

```sh
git fetch origin archive/deepseek-experiments
git branch recovered-d0-setup-first 98a27e374668c43967dcf62bd98f669abd0abff2
```

## Repository-wide retirement (2026-12-02)

All remaining experiment branches, local worktree heads and checkpoint refs
were retired on 2026-12-02. Only `python-0.6` and this archive branch remain on
GitHub. The commits after `f4ce1408` on this branch keep every retired
tip reachable. Their first parent is the previous archive tip, and each extra
parent is one independent experiment tip. They add no source changes.

A second retirement on 2026-12-10 removed the topic branches and worktrees of
the 2026-12-03 to 2026-12-10 campaigns (ETP throughput, dedup, Gemma 4 V100
port, GB10). Their rows follow the first retirement's rows in the manifest;
the commits after `b7ea3957` keep their unmerged tips reachable the same way.

[`experiment-archive-manifest.tsv`](experiment-archive-manifest.tsv) maps
each retired ref name to its exact commit. Its `status` column means:

| Status | Meaning |
| --- | --- |
| `merged` | The commit is an ancestor of `python-0.6`. |
| `patch-equivalent` | Every commit has an identical patch in `python-0.6`. The exact commit is still kept here. |
| `archived` | Unmerged experimental work, kept reachable from this branch. |
| `in-archive` | The commit was already preserved by the DeepSeek archive above. |

Ref prefixes: `heads/` were local branches, `remotes/origin/` were GitHub
branches, `checkpoints/` were hidden checkpoint refs, and `wt-heads/` were
detached worktree heads, named after their directory. Ignored
`task-artifacts/` evidence from the removed worktrees is kept on the
development host, not in Git.

To restore one, look up its commit in the manifest and create a branch:

```sh
git fetch origin archive/deepseek-experiments
grep 'heads/codex/ds41-fastrua-d7-staged-c1' docs/experiment-archive-manifest.tsv
git branch codex/ds41-fastrua-d7-staged-c1 6ff9d7fb973cc2ea45371f0b5cfabb6583207451
```
