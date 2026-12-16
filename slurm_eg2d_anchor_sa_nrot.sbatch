#!/bin/bash -l
#SBATCH -J 2DKP-EG2D-anchor-SA-nrot
#SBATCH --array=0-79
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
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
export LC_ALL=C
instances=()
for n in 30 50 100 200; do
    for class in D S T U W; do
        for kind in C R; do
            for percent in 25 75; do
                path="Egeblad/ep2/ep2-${n}-${class}-${kind}-${percent}.2kp"
                if [ ! -f "${path}" ]; then
                    echo "Missing instance: ${path}" >&2
                    exit 1
                fi
                instances+=("${path}")
            done
        done
    done
done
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
name="$(basename "${instance}" .2kp)"
results_dir="${SLURM_SUBMIT_DIR}/results_EG2D_anchor_SA_nrot/${SLURM_ARRAY_JOB_ID}"
mkdir -p "${results_dir}"
echo "Anchor SA task ${SLURM_ARRAY_TASK_ID}: ${name} -> ${results_dir}/${name}.json"
trap 'echo "Anchor SA failed: task ${SLURM_ARRAY_TASK_ID}, instance ${name}, exit $?" >&2' ERR

# Older native builds only tracked the first 128 item IDs during repair.
if [[ "${name}" == ep2-200-* ]]; then
    src="${SLURM_SUBMIT_DIR}/3dkp_wendt1412"
    if ! grep -Eq '^#define MAX_N 200([[:space:]]|$)' "${src}/native_anchor_core.c" ||
       ! grep -Fq 'mask[ANCHOR_MASK_WORDS]' "${src}/native_anchor_sa/src/incremental.h"; then
        echo "200-item Anchor SA requires the complete 76ad5361 update. Sync 3dkp_wendt1412 including native_anchor_sa/src/incremental.h before resubmitting." >&2
        exit 1
    fi
fi

# Override with sbatch --export=ALL,EG2D_ANCHOR_SA_SECONDS=3600.
python3 -X faulthandler - "${instance}" "${results_dir}/${name}.json" "${EG2D_ANCHOR_SA_SECONDS:-600}" <<'PY'
import csv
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


def read_instance(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file, skipinitialspace=True))
    if not rows or len(rows[0]) != 3 or rows[0][0].strip() != "dim":
        raise ValueError(f"{path}: expected dim,width,height")
    width, height = (int(value) for value in rows[0][1:])
    if min(width, height) <= 0:
        raise ValueError(f"{path}: container dimensions must be positive")
    items, revenues, seen = {}, {}, set()
    for line, row in enumerate(rows[1:], 2):
        if len(row) != 6 or row[0].strip() != "rect":
            raise ValueError(f"{path}:{line}: expected rect,id,width,height,profit,copies")
        item_id, w, h, profit, copies = (int(value) for value in row[1:])
        if item_id in seen or min(w, h, copies) <= 0 or profit < 0:
            raise ValueError(f"{path}:{line}: duplicate ID or invalid item values")
        seen.add(item_id)
        for _ in range(copies):
            customer = len(items) + 1
            items[customer] = (w, h, 1)
            revenues[customer] = profit
    return width, height, items, revenues


def audit(instance, packing):
    seen = set()
    revenue = 0
    for vehicle, boxes in packing.items():
        container = instance["vehicles"][int(vehicle)]
        for index, box in enumerate(boxes):
            customer, position, dims = box["customer"], box["position"], box["dims"]
            if customer in seen or customer not in instance["items"]:
                raise ValueError("duplicate or unknown customer")
            seen.add(customer)
            if tuple(dims) != instance["items"][customer]:
                raise ValueError("changed box dimensions")
            if not all(0 <= position[a] and position[a] + dims[a] <= container[a] for a in range(3)):
                raise ValueError("wall violation")
            for other in boxes[index + 1:]:
                q, e = other["position"], other["dims"]
                if not any(position[a] + dims[a] <= q[a] or q[a] + e[a] <= position[a] for a in range(3)):
                    raise ValueError("overlap")
            revenue += instance["revenues"][customer]
    return revenue


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


path = Path(sys.argv[1])
output = Path(sys.argv[2])
seconds = float(sys.argv[3])
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG2D_ANCHOR_SA_SECONDS must be finite and positive")

width, height, items, revenues = read_instance(path)
expected_boxes = int(path.stem.split("-")[1])
if len(items) != expected_boxes:
    raise ValueError(f"{path}: expected {expected_boxes} rectangles, found {len(items)}")

# Unit depth embeds EP2 in the 3D decoder.
instance = {
    "name": path.stem,
    "n": len(items),
    "m": 1,
    "vehicles": {1: (width, height, 1)},
    "items": items,
    "revenues": revenues,
    "costs": {},
    "gamma": 0.0,
    "allow_rotations": False,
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
    allow_rotations=False,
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
    "source": "Egeblad/ep2",
    "source_file": str(path),
    "solver": "3dkp_wendt1412.native_anchor_sa",
    "status": "complete",
    "value_mode": "flat",
    "allow_rotations": False,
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
