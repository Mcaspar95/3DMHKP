#!/bin/bash -l
#SBATCH -J 2DKP-EG2D-SA-nrot
#SBATCH --array=0-79
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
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

export EG2D_SA_RESULT_DIR="${SLURM_SUBMIT_DIR}/results_EG2D_SA_nrot/${SLURM_ARRAY_JOB_ID}"
if [ "${SLURM_ARRAY_TASK_ID}" = "0" ] && [ "${EG2D_SA_SUMMARIZE:-0}" != "1" ]; then
    sbatch --dependency="afterany:${SLURM_ARRAY_JOB_ID}" \
        --job-name=2DKP-EG2D-SA-nrot-summary --array=0 \
        --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:10:00 \
        --export=ALL,EG2D_SA_SUMMARIZE=1,EG2D_SA_SUMMARY_DIR="${EG2D_SA_RESULT_DIR}" \
        "${SLURM_SUBMIT_DIR}/slurm_eg2d_SA_nrot.sbatch" \
        || echo "Summary submission failed; run summary manually in ${EG2D_SA_RESULT_DIR}" >&2
fi

if [ "${EG2D_SA_SUMMARIZE:-0}" = "1" ]; then
    python3 - <<'PY'
import json
from pathlib import Path

INSTANCE_COUNT = 80
results_dir = Path(__import__("os").environ["EG2D_SA_SUMMARY_DIR"])
rows = sorted(p for p in results_dir.glob("ep2-*.json") if p.name != "summary.json")
seen = {p.stem for p in rows}

expected = []
for n in (30, 50, 100, 200):
    for cls in ("D", "S", "T", "U", "W"):
        for kind in ("C", "R"):
            for percent in (25, 75):
                expected.append(f"ep2-{n}-{cls}-{kind}-{percent}")
missing = [name for name in expected if name not in seen]

results = [json.loads(p.read_text(encoding="utf-8")) for p in rows]
comparable = [r for r in results if r.get("one_dimensional_deviation_percent") is not None]
optimal = [r for r in results if r.get("proven_optimal")]
timed = [r for r in results if r.get("best_found_seconds") is not None]

summary = {
    "instances_expected": INSTANCE_COUNT,
    "results_present": len(results),
    "missing_instances": missing,
    "proven_optimal_against_1d_bound": len(optimal),
    "average_1d_deviation_percent": (
        sum(r["one_dimensional_deviation_percent"] for r in comparable) / len(comparable)
        if comparable else None
    ),
    "average_runtime_seconds": (
        sum(r["runtime_seconds"] for r in results) / len(results)
        if results else None
    ),
    "time_to_best_count": len(timed),
    "average_time_to_best_seconds": (
        sum(r["best_found_seconds"] for r in timed) / len(timed)
        if timed else None
    ),
}

results_dir.mkdir(parents=True, exist_ok=True)
out = results_dir / "summary.json"
out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
if missing:
    raise SystemExit("Some EP2 instance results are missing; summary is incomplete")
PY
    exit
fi

instance="${instances[${SLURM_ARRAY_TASK_ID}]}"
name="$(basename "${instance}" .2kp)"
export EG2D_SA_INSTANCE_PATH="${instance}"
export EG2D_SA_OUTPUT_PATH="${EG2D_SA_RESULT_DIR}/${name}.json"

python3 - <<'PY'
import importlib.util
import json
import os
import random
import tempfile
from argparse import Namespace
from pathlib import Path

import eg2d_opt

base = Path(os.environ["SLURM_SUBMIT_DIR"])
instance_path = Path(os.environ["EG2D_SA_INSTANCE_PATH"])
output_path = Path(os.environ["EG2D_SA_OUTPUT_PATH"])
array_id = int(os.environ["SLURM_ARRAY_TASK_ID"])

spec = importlib.util.spec_from_file_location("mhkp_sa", base / "3DMHKP-SA.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

move_profile = os.environ.get("EG2D_SA_MOVE_PROFILE", "best")
if move_profile == "best":
    sa.MOVE_WEIGHTS.update({
        "relocate": 0,
        "swap": 1,
        "2opt": 1,
        "promote": 1,
        "demote": 1,
        "orient": 0,
        "container": 0.0,
    })
elif move_profile != "baseline":
    raise SystemExit("EG2D_SA_MOVE_PROFILE must be baseline or best")

width, height, items = eg2d_opt.read_instance(instance_path)

by_type = {}
for item in items:
    key = (item["id"], item["width"], item["height"], item["profit"])
    by_type[key] = by_type.get(key, 0) + 1

with tempfile.TemporaryDirectory(prefix="eg2d_sa_nrot_") as tmp:
    tmp_path = Path(tmp) / f"{instance_path.stem}.txt"
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write("#! value-mode: flat\n")
        handle.write("BOXES\n")
        for (type_id, box_w, box_h, profit), count in sorted(by_type.items()):
            handle.write(f"{type_id + 1} {count} {box_w} {box_h} 1 {profit}\n")
        handle.write("CONTAINERS\n")
        handle.write(f"1 1 {width} {height} 1\n")

    seed = 30_000_000 + array_id
    random.seed(seed)
    args = Namespace(
        instances=None,
        instance_dir=base / "Mohanty",
        instance_files=[tmp_path],
        time_limit=600.0,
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
        tag="eg2d-SA-nrot-600s",
        results_dir=output_path.parent,
        no_report=True,
        quiet=True,
        command=(
            "slurm_eg2d_SA_nrot.sbatch -> 3DMHKP-SA.solve_instance "
            "(converted Egeblad EP2 instance)"
        ),
    )

    result = sa.solve_instance(tmp_path, args, allow_rotations=False)

bound = result["kp_bound"]
value = result["value"]
gap_percent = (100.0 * (bound - value) / bound) if bound else None

row = {
    "instance": instance_path.stem,
    "source": "Egeblad/ep2",
    "source_file": str(instance_path),
    "container": [width, height],
    "item_count": len(items),
    "allow_rotations": False,
    "move_profile": move_profile,
    "move_weights": result.get("sa", {}).get("move_weights"),
    "status": "optimal" if result.get("optimal") else "not_proven",
    "proven_optimal": bool(result.get("optimal")),
    "value": value,
    "one_dimensional_optimum": bound,
    "one_dimensional_deviation_percent": gap_percent,
    "continuous_bound": result.get("ck_bound"),
    "runtime_seconds": result.get("runtime"),
    "best_found_seconds": result.get("sa", {}).get("best_time"),
    "iterations": result.get("sa", {}).get("iterations"),
    "effective_move_weights": result.get("sa", {}).get("effective_move_weights"),
    "evaluated_neighbors_per_second": result.get("sa", {}).get("evaluated_neighbors_per_second"),
    "seed": seed,
    "time_limit_seconds": args.time_limit,
}

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(f"Result written to {output_path}", flush=True)
PY
