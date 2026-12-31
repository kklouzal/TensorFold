# Reader of the CUDA toolkit state file

How a start reads the file that describes the CUDA toolkit of a managed container.

| | |
| --- | --- |
| Code | `_read_managed_state` in `src/providerone/cuda/build.py` |
| Used | when a kernel is built in a container that sets `TF_FOUNDATION_STATE` (the [GB10 images](../../deploy/gb10/foundation.md)) |
| A change must keep | the size limit, and both errors when reading and closing fail |

- The file is JSON of at most 64 MiB. A larger file is refused.
- The stream is closed exactly once. If reading and closing both fail, both errors are reported.
- The module that joins the errors is imported only after a failure, once the file has been closed. A successful read needs nothing extra.

Tests: `tests/test_cuda_build.py`.
