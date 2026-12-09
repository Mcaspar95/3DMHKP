#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
packing_python="${PACKING_PYTHON:-python3.14}"
"$packing_python" -c 'import sys; assert sys.version_info[:3] == (3,14,10), "Full reproduction requires Python 3.14.10"'
"$packing_python" -m venv .venv
.venv/bin/python -m pip install -r requirements-benchmark.txt
.venv/bin/python prepare_runtime.py --jobs "${PACKING_BUILD_JOBS:-4}"
.venv/bin/python reproduce.py verify
printf '%s\n' 'Ready. Run .venv/bin/python reproduce.py quick, then reproduce.py full.'
