<!-- See CONTRIBUTING.md and docs/testing-methodology.md. -->

## Change

<!-- Describe the behavior or documentation change and link to related work.
Was the idea tried before? docs/development/experiments.md, experiments-before-1214.md -->

## Verification

- Checks run, with pass, fail, and skip counts
- Relevant platform, runtime, model, and revision
- Checks left pending and their scope
- The pass rule of each measurement, as written before the run

<!-- For performance changes, identify the baseline and candidate, describe
the matched serving workload, and report throughput, latency, memory, and
paired teacher-forced quality. For numerical or concurrency changes, include
the applicable exactness and failure-path checks. -->

## Review

- [ ] Reviewed by somebody other than the author (CONTRIBUTING.md, "Review").
- [ ] Rejected variants and test switches removed; what failed is recorded in the experiments page.
- [ ] No private names, paths, addresses or user text in the diff.
- [ ] Updated affected usage, recipe, API, or deployment documentation.
- [ ] Preserved source and image identities for measured results.
- [ ] Preserved licenses and notices for redistributed components.
