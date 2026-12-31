# Terminal dashboard

`providerone tui` (the "control room") shows the speed, load and memory of running ProviderOne servers in a terminal. It only
reads their HTTP endpoints.
Install the optional terminal dependencies in the same Python environment as
the ProviderOne CLI.

```sh
python -m pip install '.[tui]'
providerone tui --url http://127.0.0.1:8080
```

Pass `--url` more than once to monitor multiple endpoints. The dashboard polls
the selected endpoint's `/health` and `/metrics` routes, and accepts either the
server root or a URL ending in `/v1`. Use `--token-env` to read a bearer token
from an environment variable for authenticated endpoints. Supply only URLs
that should receive that token. Use HTTPS when monitoring outside a trusted
local network.

```sh
providerone tui --url https://inference.example.invalid/v1 --token-env PROVIDERONE_API_KEY
```

Use **j**, **k**, or the arrow keys to select an endpoint, **Space** to pause or
resume polling, **?** for help, and **q** to quit. Choose a polling interval
between 0.5 and 30 seconds with `--interval`. Missing metrics appear as a dash.
Throughput comes from changes in token counters between samples. The
dashboard uses the CUDA completion counter when available and falls back to
completed-request counters. The source appears on the throughput card.

Use demo mode for an offline preview with simulated telemetry. To export a
single frame, pass `--snapshot` with a path ending in `.svg`, `.html`, or
`.txt`. The dashboard needs a terminal at least 72 columns wide and 23 rows
high. `--color` is `auto` (default), `truecolor`, `256` or `mono`, for the display and for snapshots.

```sh
providerone tui --demo
providerone tui --demo --snapshot preview.svg --width 144 --height 42
```

With the terminal and test extras installed, run
`python -m pytest tests/control -q` from the repository root. The suite covers
loopback HTTP polling, offline snapshot generation, and a Linux pseudo-terminal
session.
