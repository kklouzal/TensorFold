# CUDA indexed checkpoint startup

How the server reads the headers of a checkpoint with many tensors before it loads weights.

| | |
| --- | --- |
| Code | `headers` in `src/providerone/cuda/capacity.py` |
| Used | always, for every CUDA family; the faster path applies to large index files |
| A change must keep | every check on the shard paths |

Large Safetensors indexes resolve each distinct shard target once during a
header operation, then recheck targets before publishing the complete mapping.
Index/schema validation, authorization of every shard, checks before opening
each file, and the native header reader remain unchanged. Small indexes keep
the original per-entry checks. No-index and explicit-file reads keep their
original paths. The operation retains no process-wide path cache.

Checkpoint metadata and file targets must remain immutable during an operation,
as required by the header reader. Publication checks reject a persistent
symlink retarget; neither the original nor optimized reader provides an atomic
filesystem snapshot or detects every transient retarget.

Measured with the Flash Next EXL3 index (304,105 entries) on an RTX PRO 2000 Blackwell: reading the headers took 84.81% less time, and a whole start
230 to 231 seconds instead of 277 to 280 (two starts each).
[Conditions](../records/measurement-archive.md#text-moved-from-recipe-and-component-pages-2026-12-25).
