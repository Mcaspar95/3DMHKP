#!/bin/bash -l
#SBATCH -J 2DKP-EG2D-anchor-SA-rot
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
    echo "Anchor SA requires a C compiler (cc) for src_wendt/native_decoder.c" >&2
    exit 1
fi

instance="${instances[${SLURM_ARRAY_TASK_ID}]}"
name="$(basename "${instance}" .2kp)"
results_dir="${SLURM_SUBMIT_DIR}/results_EG2D_anchor_SA_rot/${SLURM_ARRAY_JOB_ID}"
mkdir -p "${results_dir}"

# Override with sbatch --export=ALL,EG2D_ANCHOR_SA_SECONDS=3600.
python3 - "${instance}" "${results_dir}/${name}.json" "${EG2D_ANCHOR_SA_SECONDS:-3600}" <<'PY'
import math
import os
import sys
import time
from pathlib import Path

base = Path(os.environ["SLURM_SUBMIT_DIR"])
sys.path.insert(0, str(base / "src_wendt"))
from anchor_sa import anchor_repair_simulated_annealing
from cpu_support import audit, save
from eg2d_opt import read_instance
from metaheuristics import validate_solution
from native_decoder import BACKEND, NativeDecoder

if BACKEND is None:
    NativeDecoder()
    raise RuntimeError("The native anchor decoder was not initialized")

path = Path(sys.argv[1])
output = Path(sys.argv[2])
seconds = float(sys.argv[3])
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG2D_ANCHOR_SA_SECONDS must be finite and positive")

width, height, rectangles = read_instance(path)
items, revenues = {}, {}
for customer, rectangle in enumerate(rectangles, 1):
    items[customer] = (rectangle["width"], rectangle["height"], 1)
    revenues[customer] = rectangle["profit"]
expected_boxes = int(path.stem.split("-")[1])
if len(items) != expected_boxes:
    raise ValueError(f"{path}: expected {expected_boxes} rectangles, found {len(items)}")

# Unit depth embeds EP2 in the 3D decoder; only in-plane rotations can fit.
instance = {
    "name": path.stem,
    "n": len(items),
    "m": 1,
    "vehicles": {1: (width, height, 1)},
    "items": items,
    "revenues": revenues,
    "costs": {},
    "gamma": 0.0,
    "allow_rotations": True,
}

seed = 30_000_000 + int(os.environ["SLURM_ARRAY_TASK_ID"])
history = []
started = time.monotonic()


def observe_best(solution):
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
    population_size=50,
    cotrans_probability=0.1,
    allow_rotations=True,
    best_observer=observe_best,
)
runtime = time.monotonic() - started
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
    "solver": "anchor_repair_simulated_annealing",
    "status": "complete",
    "value_mode": "flat",
    "allow_rotations": True,
    "container": list(instance["vehicles"][1]),
    "item_count": len(items),
    "value": solution.revenue,
    "runtime_seconds": runtime,
    "time_limit_seconds": seconds,
    "best_found_seconds": history[-1]["seconds"],
    "iterations": solution.search_steps,
    "population_size": 50,
    "cotrans_probability": 0.1,
    "cooling_rate": 0.9995,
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
