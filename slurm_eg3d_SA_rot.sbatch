#!/bin/bash -l
#SBATCH -J 3DKP-EG3D-SA-rot
#SBATCH --array=0-59
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=3:00:00
#SBATCH --mail-type=END,FAIL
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

instance="${instances[${SLURM_ARRAY_TASK_ID}]}"
name="$(basename "${instance}" .txt)"
results_dir="${EG3D_SA_RESULT_DIR:-${SLURM_SUBMIT_DIR}/results_EG3D_SA_rot/${SLURM_ARRAY_JOB_ID}}"
mkdir -p "${results_dir}"

# Override with: sbatch --export=ALL,EG3D_SA_SECONDS=900,EG3D_SA_MOVE_PROFILE=tuned
python3 - "${instance}" "${results_dir}/${name}.json" "${EG3D_SA_SECONDS:-300}" <<'PY'
import importlib.util
import json
import math
import os
import random
import time
from argparse import Namespace
from pathlib import Path

base = Path(os.environ["SLURM_SUBMIT_DIR"])
instance_path = Path(__import__("sys").argv[1])
output_path = Path(__import__("sys").argv[2])
time_limit = float(__import__("sys").argv[3])

if not math.isfinite(time_limit) or time_limit <= 0:
    raise ValueError("EG3D_SA_SECONDS must be finite and positive")

array_id = int(os.environ["SLURM_ARRAY_TASK_ID"])

spec = importlib.util.spec_from_file_location("mhkp_sa", base / "3DMHKP-SA.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

move_profile = os.environ.get("EG3D_SA_MOVE_PROFILE", "tuned")
base_weights = dict(sa.MOVE_WEIGHTS)
profile_weights = {
    "o1_p1_d1_o4": {
        **base_weights,
        "relocate": 0,
        "swap": 0,
        "2opt": 1,
        "promote": 1,
        "demote":1,
        "orient": 4,
        "container": 0.0,
    },
    "s1_p1_d_1_o4": {
        **base_weights,
        "relocate": 0,
        "swap": 1,
        "2opt": 0,
        "promote": 1,
        "demote": 1,
        "orient": 4,
        "container": 0.0,
    },
    "s1_o1_p1_d1_o4": {
    **base_weights,
    "relocate": 1,
    "swap": 1,
    "2opt": 1,
    "promote": 1,  
    "demote": 1,  
    "orient": 4,   
    "container": 0,
},

}
profile_weights["tuned"] = profile_weights["s1_o1_p1_d1_o4"]
if move_profile not in profile_weights:
    raise SystemExit("Unknown EG3D_SA_MOVE_PROFILE: " + move_profile)
selected_weights = profile_weights[move_profile]
if selected_weights is not None:
    sa.MOVE_WEIGHTS.clear()
    sa.MOVE_WEIGHTS.update(selected_weights)

seed = 30_000_000 + array_id
random.seed(seed)

args = Namespace(
    instances=None,
    instance_dir=base / "Mohanty",
    instance_files=[instance_path],
    time_limit=time_limit,
    max_iterations=sa.MAX_ITERATIONS,
    t_init=sa.T_INIT,
    t_init_fraction=sa.T_INIT_FRACTION,
    alpha=sa.ALPHA,
    t_min=sa.T_MIN,
    reheat_threshold=sa.REHEAT_THRESHOLD,
    reheat_fraction=sa.REHEAT_FRACTION,
    schedule=sa.SCHEDULE,
    no_calibrate=False,
    reheat_decay=sa.REHEAT_DECAY,
    ep_limit=sa.EP_LIMIT,
    seed=seed,
    value_mode="flat",
    greedy_only=False,
    tag="eg3d-SA-rot-900s",
    results_dir=output_path.parent,
    no_report=True,
    quiet=True,
    command=(
        "slurm_eg3d_SA_rot.sbatch -> 3DMHKP-SA.solve_instance "
        "(Egeblad EP3 instance)"
    ),
)

started = time.monotonic()
result = sa.solve_instance(instance_path, args, allow_rotations=True)
runtime = time.monotonic() - started

if result["verification"] != "ok":
    raise ValueError(f"SA packing failed verification: {result['verification']}")

inst = sa.build_instance(instance_path, value_mode=args.value_mode, allow_rotations=True)
container = list(inst["containers"][0]["dims"]) if inst["containers"] else None

bound = result["kp_bound"]
value = result["value"]
gap_percent = (100.0 * (bound - value) / bound) if bound else None

row = {
    "instance": instance_path.stem,
    "source": "Egeblad/ep3",
    "source_file": str(instance_path),
    "container": container,
    "item_count": len(inst["boxes"]),
    "allow_rotations": True,
    "move_profile": move_profile,
    "status": "optimal" if result.get("optimal") else "not_proven",
    "proven_optimal": bool(result.get("optimal")),
    "value": value,
    "one_dimensional_optimum": bound,
    "one_dimensional_deviation_percent": gap_percent,
    "continuous_bound": result.get("ck_bound"),
    "runtime_seconds": runtime,
    "best_found_seconds": result.get("sa", {}).get("best_time"),
    "iterations": result.get("sa", {}).get("iterations"),
    "move_weights": result.get("sa", {}).get("move_weights"),
    "effective_move_weights": result.get("sa", {}).get("effective_move_weights"),
    "evaluated_neighbors_per_second": result.get("sa", {}).get("evaluated_neighbors_per_second"),
    "seed": seed,
    "time_limit_seconds": args.time_limit,
}

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(f"Result written to {output_path}", flush=True)
PY
