#!/bin/bash -l
#SBATCH -J 3DMHKP-EG3D-anchor-SA-rot
#SBATCH --array=0-59
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=2:00:00
#SBATCH --mail-type=END,FAIL
##SBATCH --constraint="EPYC_7262"
#SBATCH --constraint="XEON_E5_2637v3"

set -euo pipefail
source /home/mcaspar/3DPCPTP/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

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
if ! command -v cc >/dev/null 2>&1; then
    echo "Anchor SA requires a C compiler (cc) for 3dkp_wendt1412/native_anchor_core.c" >&2
    exit 1
fi
if [ ! -f "${SLURM_SUBMIT_DIR}/3dkp_wendt1412/native_anchor_core.c" ]; then
    echo "Missing native Anchor-SA sources in ${SLURM_SUBMIT_DIR}/3dkp_wendt1412" >&2
    exit 1
fi

instance="${instances[${SLURM_ARRAY_TASK_ID}]}"
name="$(basename "${instance}" .txt)"
results_dir="${SLURM_SUBMIT_DIR}/results_EG3D_anchor_SA_rot/${SLURM_ARRAY_JOB_ID}"
mkdir -p "${results_dir}"

# Override with sbatch --export=ALL,EG3D_ANCHOR_SA_SECONDS=3600.
python3 - "${instance}" "${results_dir}/${name}.json" "${EG3D_ANCHOR_SA_SECONDS:-300}" <<'PY'
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

base = Path(os.environ["SLURM_SUBMIT_DIR"])
sys.path.insert(0, str(base / "3dkp_wendt1412"))
from anchor_sa import anchor_repair_simulated_annealing
from metaheuristics import validate_solution
from native_anchor import backend


def save(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def audit(instance: dict, packing: dict) -> float:
    seen = set()
    revenue = 0
    for vehicle, boxes in packing.items():
        container = instance["vehicles"][int(vehicle)]
        for index, box in enumerate(boxes):
            customer = box["customer"]
            position = box["position"]
            dims = box["dims"]
            if customer in seen:
                raise ValueError("duplicate customer")
            seen.add(customer)
            if sorted(dims) != sorted(instance["items"][customer]):
                raise ValueError("changed box dimensions")
            if not all(0 <= position[a] and position[a] + dims[a] <= container[a] for a in range(3)):
                raise ValueError("wall violation")
            for other in boxes[index + 1:]:
                q, e = other["position"], other["dims"]
                if not any(position[a] + dims[a] <= q[a] or q[a] + e[a] <= position[a] for a in range(3)):
                    raise ValueError("overlap")
            revenue += instance["revenues"][customer]
    return revenue


path = Path(sys.argv[1])
output = Path(sys.argv[2])
seconds = float(sys.argv[3])
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG3D_ANCHOR_SA_SECONDS must be finite and positive")

spec = importlib.util.spec_from_file_location("mhkp_sa", base / "3DMHKP-SA.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)
box_types, container_types = sa.parse_instance(path)
if len(container_types) != 1 or container_types[0]["count"] != 1:
    raise ValueError(f"{path}: expected exactly one container")

items, revenues = {}, {}
for box in box_types:
    for _ in range(box["count"]):
        customer = len(items) + 1
        items[customer] = box["dims"]
        revenues[customer] = box["coef"]
expected_boxes = int(path.stem.split("-")[1])
if len(items) != expected_boxes:
    raise ValueError(f"{path}: expected {expected_boxes} boxes, found {len(items)}")

instance = {
    "name": path.stem,
    "n": len(items),
    "m": 1,
    "vehicles": {1: container_types[0]["dims"]},
    "items": items,
    "revenues": revenues,
    "costs": {},
    "gamma": 0.0,
    "allow_rotations": True,
}

seed = 30_000_000 + int(os.environ["SLURM_ARRAY_TASK_ID"])
history = []
# Compile/load before timing. Timed schedules require native mode and do not fall back.
backend()
started = time.monotonic()


def observe_best(snapshot):
    solution = snapshot.best_feasible_solution
    if not history or solution.revenue > history[-1]["value"]:
        history.append({
            "seconds": time.monotonic() - started,
            "value": solution.revenue,
        })


solution = anchor_repair_simulated_annealing(
    instance,
    iterations=10**18,
    seed=seed,
    time_limit=seconds,
    population_size=1,
    cotrans_probability=0.0,
    allow_rotations=True,
    schedule="reheating",
    progress_callback=observe_best,
)
runtime = time.monotonic() - started
if not history or solution.revenue > history[-1]["value"]:
    history.append({"seconds": runtime, "value": solution.revenue})
validate_solution(instance, solution)
packing = {
    str(vehicle): [
        {
            "customer": box.customer,
            "position": list(box.position),
            "dims": list(box.dims),
        }
        for box in boxes
    ]
    for vehicle, boxes in solution.packing.items()
}
if audit(instance, packing) != solution.revenue:
    raise ValueError("Audited packing profit does not match the SA solution")

result = {
    "instance": path.stem,
    "source": "Egeblad/ep3",
    "source_file": str(path),
    "solver": "3dkp_wendt1412.native_anchor_sa",
    "status": "complete",
    "value_mode": "flat",
    "allow_rotations": True,
    "container": list(instance["vehicles"][1]),
    "item_count": len(items),
    "value": solution.revenue,
    "runtime_seconds": runtime,
    "time_limit_seconds": seconds,
    "best_found_seconds": history[-1]["seconds"],
    "best_found_time_note": "First observed in a native progress snapshot; actual discovery may be earlier.",
    "iterations": solution.search_steps,
    "population_size": 1,
    "cotrans_probability": 0.0,
    "schedule": "reheating",
    "final_temperature": solution.temperature,
    "acceptance_rate": solution.acceptance_rate,
    "seed": seed,
    "verification": "ok",
    "history": history,
    "packing": packing,
}
save(output, result)
print(f"Result written to {output}: value={solution.revenue}", flush=True)
PY
