# GB10 progress file

How the benchmark tools report progress and wait for a hot GPU.

| | |
| --- | --- |
| Code | `tools/gb10_progress.py` (classes `Progress`, `HotGate`), with file handling from `tools/gb10_io.py` |
| Used | by `tools/campaign_bench.py` and the tools that import these names from it. Not part of the server |
| A change must keep | the JSON format and cadence of the progress file, and the rules below |

- `Progress` writes one small JSON file with the current phase and request. It writes a temporary file and replaces the old one atomically, so a reader never
  sees half a file. There is no `fsync`.
- `HotGate` waits before each prompt while a "hot" file exists (`TFC_HOT_FLAG`, written by the guard of the test run). No file means the host is cool enough. After
  `max_s` seconds the tool stops with the reason that is written in the file.
- If the file can be neither read nor checked, the tool stops too. It never sends a prompt to a host that may be hot.
- A failed close is fatal. It is never read as "cool" and never hidden in the reason text.
- Reading host values (temperature, memory) may fail without stopping the run; the value is then marked as unavailable.

Tests: `tests/test_gb10_progress.py`. They check the format, the cadence, the replacement and failed closes with temporary files.
