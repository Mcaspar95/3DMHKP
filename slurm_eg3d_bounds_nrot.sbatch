#!/bin/bash -l
#SBATCH -J 3DMHKP-EG3D-bounds-nrot
#SBATCH --array=0-59
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --constraint="XEON_E5_2637v3"
#SBATCH --mail-type=END,FAIL

##Families of Bounds:
##fs20
##fs40
##lifting
##covers
##slp (disabled)
##phi_composed
##ccm1 (disabled)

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
results_dir="${SLURM_SUBMIT_DIR}/results_EG3D_bounds_nrot/${SLURM_ARRAY_JOB_ID}"
mkdir -p "${results_dir}"

# Override with sbatch --export=ALL,EG3D_BOUNDS_SECONDS=1800.
python3 - "${instance}" "${results_dir}/${name}.json" "${EG3D_BOUNDS_SECONDS:-1800}" <<'PY'
import importlib.util
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

path = Path(sys.argv[1])
output = Path(sys.argv[2])
seconds = float(sys.argv[3])
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG3D_BOUNDS_SECONDS must be finite and positive")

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

started = time.monotonic()
from knapsack_bounds import DEFAULT_FAMILIES, build, certified_lp
families = tuple(f for f in DEFAULT_FAMILIES if f not in {"slp", "ccm1"})
p, A, b, metadata = build(
    container, items, rotate=False, stage="enhanced",
    candidate_families=families,
)
ub, _, cert = certified_lp(p, A, b, seconds=seconds)
runtime = time.monotonic() - started

prev = metadata.get("candidates", {}).get("exact_lp_upper")
if prev and Fraction(*prev) < ub:
    ub = Fraction(*prev)
    cert = metadata["candidates"]["root_lp_certificate"]

result = {
    "instance": path.stem,
    "source": "Egeblad/ep3",
    "source_file": str(path),
    "solver": "knapsack_bounds.enhanced",
    "status": "complete",
    "allow_rotations": False,
    "container": list(container),
    "item_count": len(items),
    "runtime_seconds": runtime,
    "lp_seconds": seconds,
    "stage": metadata.get("stage", "enhanced"),
    "rows": int(A.shape[0]),
    "columns": int(A.shape[1]),
    "certified_upper": [int(ub.numerator), int(ub.denominator)],
    "certificate": cert,
    "integer_profit_upper": int(ub.numerator // ub.denominator),
}

output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(f"Result written to {output}: UB={ub}", flush=True)
PY
