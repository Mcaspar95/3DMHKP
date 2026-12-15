#!/bin/bash -l
#SBATCH -J 2DKP-EG2D-bounds-nrot
#SBATCH --array=0-79
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=02:30:00
#SBATCH --constraint="XEON_E5_2637v3"
#SBATCH --mail-type=END,FAIL

set -euo pipefail
source /home/mcaspar/.3DMHKP314/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
cd "${SLURM_SUBMIT_DIR}"
if [[ ! -f "${SLURM_SUBMIT_DIR}/3dkp_wendt1412/packing_bounds.py" ]]; then
    echo "Missing bound code in ${SLURM_SUBMIT_DIR}/3dkp_wendt1412" >&2
    exit 1
fi

# EG2D_BOUNDS_SECONDS is the bound solver limit; construction/compilation is extra.
python3 -E - "${SLURM_ARRAY_TASK_ID}" "${EG2D_BOUNDS_SECONDS:-3600}" \
    "${SLURM_SUBMIT_DIR}/Egeblad/ep2" \
    "${SLURM_SUBMIT_DIR}/results_EG2D_bounds_nrot/${SLURM_ARRAY_JOB_ID}" \
    "${SLURM_SUBMIT_DIR}/3dkp_wendt1412" <<'PY'
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

code_dir = Path(sys.argv[5]).resolve()
sys.path.insert(0, str(code_dir))
from packing_bounds import prepare_instance, run_bound

# The upstream Linux runtime builder records a compatible private HiGHS library.
# An explicit PACKING_HIGHS_LIBRARY always takes precedence.
runtime_file = Path.home() / ".cache" / "3dkp-native-bounds" / "runtime.json"
if (sys.platform.startswith("linux")
        and os.environ.get("PACKING_BOUNDS_BACKEND", "native") == "native"
        and "PACKING_HIGHS_LIBRARY" not in os.environ
        and runtime_file.is_file()):
    runtime = json.loads(runtime_file.read_text(encoding="utf-8"))
    library = Path(runtime["highs_library"])
    if not library.is_file():
        raise FileNotFoundError(f"HiGHS library in {runtime_file} does not exist: {library}")
    os.environ["PACKING_HIGHS_LIBRARY"] = str(library)
    print(f"Using prepared HiGHS library: {library}", flush=True)

task = int(sys.argv[1])
seconds = float(sys.argv[2])
input_dir = Path(sys.argv[3]).resolve()
output = Path(sys.argv[4]).resolve()
names = [
    f"ep2-{n}-{cls}-{kind}-{percent}"
    for n in (30, 50, 100, 200)
    for cls in ("D", "S", "T", "U", "W")
    for kind in ("C", "R")
    for percent in (25, 75)
]
if not 0 <= task < len(names):
    raise ValueError(f"Expected task 0-79; got {task}")
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG2D_BOUNDS_SECONDS must be finite and positive")

name = names[task]
source = input_dir / f"{name}.2kp"
source_bytes = source.read_bytes()
with source.open(newline="", encoding="utf-8") as file:
    rows = list(csv.reader(file, skipinitialspace=True))
if not rows or len(rows[0]) != 3 or rows[0][0].strip() != "dim":
    raise ValueError(f"{source}: expected dim,width,height")
width, height = (int(value) for value in rows[0][1:])
if min(width, height) <= 0:
    raise ValueError(f"{source}: container dimensions must be positive")

items = {}
revenues = {}
seen = set()
for line, row in enumerate(rows[1:], 2):
    if len(row) != 6 or row[0].strip() != "rect":
        raise ValueError(f"{source}:{line}: expected rect,id,width,height,profit,copies")
    item_id, w, h, profit, copies = (int(value) for value in row[1:])
    if item_id in seen or min(w, h, copies) <= 0 or profit < 0:
        raise ValueError(f"{source}:{line}: duplicate ID or invalid item values")
    seen.add(item_id)
    for _ in range(copies):
        index = len(items)
        items[index] = (w, h, 1)
        revenues[index] = profit
if len(items) != int(name.split("-")[1]):
    raise ValueError(f"{source}: item count does not match instance name")

# A unit-height container embeds each rectangle in the 3D bound model.
instance = {
    "name": name,
    "m": 1,
    "vehicles": {0: (width, height, 1)},
    "items": items,
    "revenues": revenues,
    "allow_rotations": False,
}
payload = prepare_instance(instance)
method = "Enhanced bound stack (v2)"
mode = "Integer (binary)"
print(f"{name}: starting {method} without rotations, solver limit {seconds:g} seconds", flush=True)
started = time.monotonic()
try:
    result = run_bound(payload, method=method, mode=mode, time_limit=seconds)
except ValueError as exc:
    if "Unsupported HiGHS integer ABI" in str(exc):
        raise RuntimeError(
            "Native bounds need a HiGHS library exporting the C API with 32-bit "
            "integers. On the cluster, activate the job's Python environment "
            f"and run python3 {code_dir / 'prepare_native_bounds_runtime.py'} once; "
            "then resubmit. If PACKING_HIGHS_LIBRARY is set, ensure it points "
            "to a compatible library matching the installed highspy version."
        ) from exc
    raise
runtime = time.monotonic() - started
ub = result.get("upper_bound")
if ub is None or not math.isfinite(ub) or ub < 0:
    raise ValueError(f"{name}: invalid upper bound {ub!r}")

summary = {
    "instance": name, "source_file": str(source),
    "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
    "container": [width, height], "item_count": len(items),
    "allow_rotations": False, "time_limit_seconds": seconds,
    "solver": "3dkp_wendt1412.packing_bounds.run_bound",
    "method": method, "mode": mode, "status": result.get("status"),
    "upper_bound": ub, "integer_profit_upper": math.floor(ub),
    "runtime_seconds": runtime, "solver_seconds": result.get("seconds"),
    "construction_seconds": result.get("construction_seconds"),
    "bound_source": result.get("bound_source"),
    "solver_backend": result.get("solver"),
    "solver_message": result.get("solver_message"),
    "rows": result.get("rows"), "variables": result.get("variables"),
    "excluded": result.get("excluded"),
}
output.mkdir(parents=True, exist_ok=True)
tmp = output / f"{name}.json.tmp"
tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
tmp.replace(output / f"{name}.json")
print(f"{name}: upper bound {ub}, status {result.get('status')}", flush=True)
PY
