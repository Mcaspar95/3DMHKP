#!/bin/bash -l
#SBATCH -J 3DMHKP-EG3D-cpsat-bounds-nrot
#SBATCH --array=0-59
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:10:00
#SBATCH --constraint="XEON_E5_2637v3"
#SBATCH --mail-type=END,FAIL

set -euo pipefail
source /home/mcaspar/3DPCPTP/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
: "${PACKING_BOUNDS_BACKEND:=python}"
export PACKING_BOUNDS_BACKEND

cd "${SLURM_SUBMIT_DIR}"
shopt -s nullglob
export LC_ALL=C

instances=(Egeblad/ep3-*.txt)
if [ "${#instances[@]}" -ne 60 ]; then
    echo "Expected 60 Egeblad ep3 instances, found ${#instances[@]}" >&2
    exit 1
fi
if [[ ! "${SLURM_ARRAY_TASK_ID}" =~ ^[0-9]+$ ]] || \
   [ "${SLURM_ARRAY_TASK_ID}" -ge "${#instances[@]}" ]; then
    echo "Invalid array task ID: ${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
fi
if [ ! -d "${SLURM_SUBMIT_DIR}/bound-stack/src/knapsack_bounds" ]; then
    echo "Missing bound-stack sources at ${SLURM_SUBMIT_DIR}/bound-stack/src/knapsack_bounds" >&2
    exit 1
fi
if [ "${PACKING_BOUNDS_BACKEND}" = "native" ] && ! command -v c++ >/dev/null 2>&1; then
    echo "PACKING_BOUNDS_BACKEND=native requires a C++ compiler (c++)" >&2
    exit 1
fi

instance="${instances[${SLURM_ARRAY_TASK_ID}]}"
name="$(basename "${instance}" .txt)"
results_dir="${SLURM_SUBMIT_DIR}/results_EG3D_cp_sat_bounds_nrot/${SLURM_ARRAY_JOB_ID}"
mkdir -p "${results_dir}"

# Override with: sbatch --export=ALL,EG3D_CP_SAT_BOUNDS_SECONDS=3600
python3 - "${instance}" "${results_dir}/${name}.json" "${EG3D_CP_SAT_BOUNDS_SECONDS:-3600}" <<'PY'
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
output = Path(sys.argv[2])
seconds = float(sys.argv[3])
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG3D_CP_SAT_BOUNDS_SECONDS must be finite and positive")

base = Path(os.environ["SLURM_SUBMIT_DIR"])
sys.path.insert(0, str(base / "bound-stack" / "src"))

spec = importlib.util.spec_from_file_location("mhkp_sa", base / "3DMHKP-SA.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

box_types, container_types = sa.parse_instance(path)
if len(container_types) != 1 or container_types[0]["count"] != 1:
    raise ValueError(f"{path}: expected exactly one container")

container = tuple(int(v) for v in container_types[0]["dims"])
items = []
for box in box_types:
    dims = tuple(int(v) for v in box["dims"])
    profit = float(box["coef"])
    for _ in range(int(box["count"])):
        items.append((dims, profit))

expected_boxes = int(path.stem.split("-")[1])
if len(items) != expected_boxes:
    raise ValueError(f"{path}: expected {expected_boxes} boxes, found {len(items)}")

from knapsack_bounds import run_bound

payload = {
    "container": container,
    "items": items,
    "allow_rotations": False,
    "excluded": 0,
    "name": path.stem,
}

started = time.monotonic()
result = run_bound(
    payload,
    method="Enhanced bound stack (v2)",
    mode="Integer (binary)",
    time_limit=seconds,
)
runtime = time.monotonic() - started

upper_bound = result.get("upper_bound")
integer_ub = int(upper_bound) if upper_bound is not None else None

out = {
    "instance": path.stem,
    "source": "Egeblad/ep3",
    "source_file": str(path),
    "solver": "knapsack_bounds.run_bound",
    "status": result.get("status"),
    "allow_rotations": False,
    "container": list(container),
    "item_count": len(items),
    "runtime_seconds": runtime,
    "solver_seconds": result.get("seconds"),
    "time_limit_seconds": seconds,
    "method": result.get("method"),
    "mode": result.get("mode"),
    "bound_source": result.get("bound_source"),
    "upper_bound": upper_bound,
    "integer_profit_upper": integer_ub,
    "model_value": result.get("model_value"),
    "rows": result.get("rows"),
    "variables": result.get("variables"),
    "solver_backend": result.get("solver"),
    "solver_message": result.get("solver_message"),
    "construction_seconds": result.get("construction_seconds"),
    "metadata": result.get("metadata"),
    "excluded": result.get("excluded"),
}

output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(
    f"Result written to {output}: UB={upper_bound}, status={result.get('status')}, solver={result.get('solver')}",
    flush=True,
)
PY
