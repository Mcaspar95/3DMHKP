#!/bin/bash -l
#SBATCH -J 3DMHKP-EG3D-native-bounds-rot
#SBATCH --array=0-59
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=02:30:00
#SBATCH --constraint="XEON_E5_2637v3"
#SBATCH --mail-type=END,FAIL

set -euo pipefail
source /home/mcaspar/.3DMHKP314/bin/activate
runtime_path="${HOME}/.cache/3dkp-native-bounds/runtime.json"
if [[ -z "${PACKING_HIGHS_LIBRARY:-}" && ! -f "${runtime_path}" ]]; then
    echo "Prepare the compatible HiGHS runtime first: python3 ${SLURM_SUBMIT_DIR}/3dkp_wendt1412/prepare_native_bounds_runtime.py" >&2
    exit 1
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PACKING_BOUNDS_BACKEND=native
# An explicitly exported compatible library overrides the prepared runtime.

cd "${SLURM_SUBMIT_DIR}"
python3 -E - "${SLURM_ARRAY_TASK_ID}" "${EG3D_BOUNDS_SECONDS:-3600}" \
    "${SLURM_SUBMIT_DIR}/results_EG3D_native_bounds_rot/${SLURM_ARRAY_JOB_ID}" <<'PY'
import json
import hashlib
import math
import os
import re
import sys
from pathlib import Path

base = Path(os.environ["SLURM_SUBMIT_DIR"])
source = base / "3dkp_wendt1412"
sys.path.insert(0, str(source))
if "PACKING_HIGHS_LIBRARY" not in os.environ:
    runtime_path = Path.home() / ".cache" / "3dkp-native-bounds" / "runtime.json"
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    highs_library = Path(runtime["highs_library"])
    if not highs_library.is_file() or hashlib.sha256(highs_library.read_bytes()).hexdigest() != runtime["library_sha256"]:
        raise RuntimeError(f"Prepared HiGHS library is missing or changed: {highs_library}")
    os.environ["PACKING_HIGHS_LIBRARY"] = str(highs_library)

# native_packing_bounds loads native_bounds.cpp and builds it with the
# pybind11 headers in native_bounds_vendor.
from instance_io import load_instance
from packing_bounds import prepare_instance, run_bound

task = int(sys.argv[1])
seconds = float(sys.argv[2])
output = Path(sys.argv[3]).resolve()
inputs = sorted((source / "instances" / "Pisinger_Egeblad_09").glob("ep3-*.json"))
inputs = [path for path in inputs if re.fullmatch(r"ep3-(20|40|60)-[CDFLU]-[CR]-(50|90)\.json", path.name)]
if len(inputs) != 60 or not 0 <= task < len(inputs):
    raise ValueError(f"Expected 60 EP3 JSON inputs and task 0-59; got {len(inputs)} inputs, task {task}")
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG3D_BOUNDS_SECONDS must be finite and positive")

path = inputs[task]
instance = load_instance(path)
instance["allow_rotations"] = True
payload = prepare_instance(instance)
method = "Enhanced bound stack (v2)"
mode = "Integer (binary)"
result = run_bound(payload, method=method, mode=mode, time_limit=seconds)
if not result.get("solver", "").startswith("Native C++ / GMP / HiGHS "):
    raise RuntimeError(f"Expected native C++ bounds solver, got {result.get('solver')!r}")

record = {
    "instance": path.stem,
    "source_file": str(path),
    "solver_source": "3dkp_wendt1412/native_bounds.cpp",
    "allow_rotations": True,
    "method": method,
    "mode": mode,
    "status": result["status"],
    "upper_bound": result["upper_bound"],
    "model_value": result["model_value"],
    "bound_source": result["bound_source"],
    "solver": result["solver"],
    "solver_message": result["solver_message"],
    "runtime_seconds": result["seconds"],
    "construction_seconds": result["construction_seconds"],
    "solver_time_limit_seconds": result["solver_time_limit"],
    "rows": result["rows"],
    "variables": result["variables"],
    "row_generation_rounds": result.get("row_generation_rounds"),
    "active_rows": result.get("active_rows"),
}
output.mkdir(parents=True, exist_ok=True)
tmp = output / f"{path.stem}.json.tmp"
tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
tmp.replace(output / f"{path.stem}.json")
print(
    f"{path.stem}: upper_bound={record['upper_bound']} "
    f"status={record['status']} solver={record['solver']}",
    flush=True,
)
PY
