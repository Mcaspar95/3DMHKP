#!/bin/bash -l
#SBATCH -J 3DMHKP-EG3D-bounds-nrot
#SBATCH --array=0-59
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=02:30:00
#SBATCH --constraint="XEON_E5_2637v3"
#SBATCH --mail-type=END,FAIL

set -euo pipefail
source /home/mcaspar/.3DMHKP314/bin/activate
cd "${SLURM_SUBMIT_DIR}/packing_bounds_0912"
if [[ ! -f runtime.json ]]; then
    echo "Missing native runtime: run python3 prepare_runtime.py once in packing_bounds_0912 with the job environment active." >&2
    exit 1
fi

python3 -E - "${SLURM_ARRAY_TASK_ID}" "${EG3D_BOUNDS_SECONDS:-3600}" \
    "${SLURM_SUBMIT_DIR}/results_EG3D_bounds_nrot/${SLURM_ARRAY_JOB_ID}" <<'PY'
import json
import math
import sys
from pathlib import Path

import reproduce

task = int(sys.argv[1])
seconds = float(sys.argv[2])
output = Path(sys.argv[3]).resolve()
inputs = sorted(Path("inputs").glob("ep3-*.3kp"))
if len(inputs) != 60 or not 0 <= task < len(inputs):
    raise ValueError(f"Expected 60 EP3 inputs and task 0-59; got {len(inputs)} inputs, task {task}")
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG3D_BOUNDS_SECONDS must be finite and positive")

name = inputs[task].stem
env = reproduce.environment()
env.pop("PYTHONOPTIMIZE", None)  # Keep the worker's packing and certificate checks enabled.
runs = output / "runs"
records = {}
for model in ("integrated", "decomposed"):
    print(f"{name}: starting {model} without rotations, {seconds:g} seconds", flush=True)
    reproduce.run("worker.py", env, "--model", model, "--name", name,
                  "--rotate", 0, "--seconds", seconds, "--output-dir", runs)
    record = reproduce.validate_run(runs / f"{name}.rot0.{model}.json", seconds)
    if (record["name"], record["model"], record["rotations"]) != (name, model, False):
        raise ValueError(f"{name}: unexpected {model} record")
    records[model] = record

if len({(r["input_sha256"], r["initial_hash"]) for r in records.values()}) != 1:
    raise ValueError(f"{name}: mismatched inputs or initial packings")
lb_model = max(records, key=lambda m: records[m]["lower_bound"])
ub_model = min(records, key=lambda m: records[m]["upper_bound"])
lb = records[lb_model]["lower_bound"]
ub = records[ub_model]["upper_bound"]
if lb > ub:
    raise ValueError(f"{name}: inconsistent combined bounds {lb} > {ub}")
summary = {
    "instance": name, "allow_rotations": False, "seconds_per_model": seconds,
    "lower_bound": lb, "lower_bound_model": lb_model,
    "upper_bound": ub, "upper_bound_model": ub_model, "integer_profit_upper": ub,
    "proven_optimal": lb == ub, "gap_percent": 100 * (ub - lb) / max(1, lb),
    "runtime_seconds": sum(r["wall_seconds"] for r in records.values()),
}
tmp = output / f"{name}.json.tmp"
tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
tmp.replace(output / f"{name}.json")
print(f"{name}: {lb} <= optimum <= {ub}", flush=True)
PY
