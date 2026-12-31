# GB10 controller: commands and records

How the controller for GB10 test runs executes host commands and writes its records.

| | |
| --- | --- |
| Code | `tools/gb10_controller.py`, with file handling from `tools/gb10_io.py` |
| Used | by hand, for a run that stops the GB10 server, measures, and starts it again. Not part of the server |
| A change must keep | that an uncertain result is never reported as a success |

**Commands (`Host.command`).** One command starts one client process, with limited output size and a deadline. After a failure the controller waits five
seconds for the client to end.

- The first error is the one that is raised. Later errors of the cleanup are attached to it.
- After any client or file error the record has `complete: false`, and the state of the host counts as unknown.
- Only a command whose output was read, whose pipes were closed and whose record was written clears that unknown state.
- Nothing is retried.

**Records.** UTF-8 JSON with a final newline: write to a new file with the suffix `.new` (mode `0600`), flush, `fsync`, replace atomically, `fsync` the directory. A failed
partial file stays as evidence. If the last `fsync` fails, the new file can exist although it is not safely on disk, so the existence of a file alone proves
nothing.

The helper uses `providerone.cleanup`. A run from a frozen source packet must include `gb10_io.py` and that module.

```sh
python3 -B -m pytest tests/test_gb10_controller_io.py -q
```

The test uses fake processes and temporary files. It does not call Docker or a GPU. The [progress file](gb10-progress-io.md) is a separate tool.
