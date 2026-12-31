#!/bin/sh
set -eu
PYTHON=${1:-python3}
"$PYTHON" -m compileall -q src/providerone/control
"$PYTHON" -m pytest tests/control -q --junitxml=control-results.xml
