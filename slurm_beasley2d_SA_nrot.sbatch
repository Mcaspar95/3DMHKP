#!/bin/bash -l
#SBATCH -J 2DKP-Beasley-SA-nrot
#SBATCH --array=0-629
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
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
: "${BEASLEY_RESULT_DIR:=${SLURM_SUBMIT_DIR}/results_Beasley2D_SA_nrot/${SLURM_ARRAY_JOB_ID}}"
export BEASLEY_RESULT_DIR

if [ "${BEASLEY_SUMMARIZE:-0}" = "1" ]; then
    python3 - <<'PY'
import json
from pathlib import Path

SETS = ("ngcutfs1", "ngcutfs2", "ngcutfs3")
INSTANCES_PER_SET = 210
EXPECTED_COUNT = len(SETS) * INSTANCES_PER_SET
results_dir = Path(__import__("os").environ["BEASLEY_RESULT_DIR"])
results = []
missing = []
for set_name in SETS:
    for i in range(1, INSTANCES_PER_SET + 1):
        stem = f"{set_name}-{i:03}"
        path = results_dir / f"{stem}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("instance_name") != stem:
                raise ValueError(f"{path}: wrong instance name {data.get('instance_name')!r}")
            results.append(data)
        else:
            missing.append(stem)

comparable = [r for r in results if r.get("one_dimensional_deviation_percent") is not None]
optimal = [r for r in results if r.get("proven_optimal")]
timed = [r for r in results if r.get("best_found_seconds") is not None]

summary = {
    "instances_expected": EXPECTED_COUNT,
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
output = results_dir / "summary.json"
output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
if missing:
    raise SystemExit("Some instance results are missing; summary is incomplete")
PY
    exit
fi

case "${BEASLEY_SA_DECODER:-c}" in
    c)
        : "${SA_2D_DECODER_LIBRARY:=${SLURM_SUBMIT_DIR}/sa_2d_decoder.so}"
        export SA_2D_DECODER_LIBRARY
        if [ ! -r "${SA_2D_DECODER_LIBRARY}" ]; then
            echo "C decoder not found: ${SA_2D_DECODER_LIBRARY}. Compile it first; see README.md." >&2
            exit 1
        fi
        ;;
    python)
        unset SA_2D_DECODER_LIBRARY
        ;;
    *)
        echo "BEASLEY_SA_DECODER must be c or python" >&2
        exit 1
        ;;
esac

mkdir -p "${BEASLEY_RESULT_DIR}"
if [ "${SLURM_ARRAY_TASK_ID}" = "0" ]; then
    sbatch --dependency="afterany:${SLURM_ARRAY_JOB_ID}" \
        --job-name=2DKP-Beasley-SA-nrot-summary --array=0 \
        --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:10:00 \
        --export=ALL,BEASLEY_SUMMARIZE=1 \
        "${SLURM_SUBMIT_DIR}/slurm_beasley2d_SA.sbatch" \
        || echo "Summary submission failed; run summary manually from ${BEASLEY_RESULT_DIR}" >&2
fi

python3 - <<'PY'
import importlib.util
import json
import os
import random
import tempfile
import time
from argparse import Namespace
from pathlib import Path

import beasley2d_opt

BASE = Path(os.environ["SLURM_SUBMIT_DIR"])
results_dir = Path(os.environ["BEASLEY_RESULT_DIR"])
instance_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
if not 0 <= instance_id < 630:
    raise SystemExit("SLURM_ARRAY_TASK_ID must be in [0, 629]")

instances_per_set = 210
set_names = ("ngcutfs2", "ngcutfs3", "ngcutfs1")
set_index, local_id = divmod(instance_id, instances_per_set)
set_name = set_names[set_index]
instance_stem = f"{set_name}-{local_id + 1:03}"

spec = importlib.util.spec_from_file_location("mhkp_sa", BASE / "3DMHKP-SA.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

move_profile = os.environ.get("BEASLEY_SA_MOVE_PROFILE", "tuned")
base_weights = dict(sa.MOVE_WEIGHTS)
profile_weights = {
    "tuned": {
        **base_weights,
        "relocate": 0,
        "swap": 0.25,
        "2opt": 0.25,
        "promote": 1,
        "demote": 1,
        "orient": 0.0,
        "container": 0.0,
    },
    "orient2": {
        **base_weights,
        "relocate": 0,
        "swap": 1,
        "2opt": 1,
        "promote": 1,
        "demote": 1,
        "orient": 2,
        "container": 0.0,
    },
}
if move_profile not in profile_weights:
    raise SystemExit("BEASLEY_SA_MOVE_PROFILE must be tuned or orient2")
selected_weights = profile_weights[move_profile]
if selected_weights is not None:
    sa.MOVE_WEIGHTS.clear()
    sa.MOVE_WEIGHTS.update(selected_weights)

instance_file = BASE / "Beasley" / f"{set_name}.txt"
instances = beasley2d_opt.read_instances(instance_file)
width, height, items = instances[local_id]

by_type = {}
for item in items:
    key = (item["id"], item["width"], item["height"], item["profit"])
    by_type[key] = by_type.get(key, 0) + 1

with tempfile.TemporaryDirectory(prefix="beasley_sa_") as tmp:
    tmp_path = Path(tmp) / f"{instance_stem}.txt"
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write("#! value-mode: flat\n")
        handle.write("BOXES\n")
        for (type_id, box_w, box_h, profit), count in sorted(by_type.items()):
            handle.write(f"{type_id + 1} {count} {box_w} {box_h} 1 {profit}\n")
        handle.write("CONTAINERS\n")
        handle.write(f"1 1 {width} {height} 1\n")

    try:
        seed_offset = int(os.environ.get("BEASLEY_SA_SEED_OFFSET", "0"))
    except ValueError:
        raise SystemExit("BEASLEY_SA_SEED_OFFSET must be an integer") from None
    seed = 10_000_000 + instance_id + seed_offset
    random.seed(seed)
    started = time.monotonic()

    # 1 reproduces first-fit; larger values compare the first N feasible points.
    try:
        contact_points = int(os.environ.get("BEASLEY_SA_CONTACT_POINTS", "4"))
    except ValueError:
        raise SystemExit("BEASLEY_SA_CONTACT_POINTS must be a positive integer") from None
    args = Namespace(
        contact_points=contact_points,
        instances=None,
        instance_dir=BASE / "Mohanty",
        instance_files=[tmp_path],
        time_limit=100.0,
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
        tag="beasley2d-SA-nrot-30s",
        results_dir=results_dir,
        no_report=True,
        quiet=True,
        command=(
            "slurm_beasley2d_SA.sbatch -> 3DMHKP-SA.solve_instance "
            "(converted Beasley 2D instance)"
        ),
    )

    result = sa.solve_instance(tmp_path, args, allow_rotations=False)
    runtime = time.monotonic() - started

if result["verification"] != "ok":
    raise ValueError(f"SA packing failed verification: {result['verification']}")

bound = result["kp_bound"]
value = result["value"]
gap_percent = (100.0 * (bound - value) / bound) if bound else None

output = {
    "instance": local_id + 1,
    "source": f"Beasley/{set_name}",
    "source_file": str(instance_file),
    "instance_name": instance_stem,
    "container": [width, height],
    "item_count": len(items),
    "allow_rotations": False,
    "placement_rule": "first_fit" if contact_points == 1 else "max_contact",
    "contact_points": contact_points,
    "decoder": "c" if os.environ.get("SA_2D_DECODER_LIBRARY") else "python",
    "move_profile": move_profile,
    "move_weights": result["sa"]["move_weights"],
    "effective_move_weights": result["sa"]["effective_move_weights"],
    "evaluated_neighbors_per_second": result["sa"]["evaluated_neighbors_per_second"],
    "status": "optimal" if result.get("optimal") else "not_proven",
    "proven_optimal": bool(result.get("optimal")),
    "value": value,
    "one_dimensional_optimum": bound,
    "one_dimensional_deviation_percent": gap_percent,
    "continuous_bound": result.get("ck_bound"),
    "runtime_seconds": runtime,
    "best_found_seconds": result.get("sa", {}).get("best_time"),
    "iterations": result.get("sa", {}).get("iterations"),
    "seed": seed,
    "time_limit_seconds": args.time_limit,
}

results_dir.mkdir(parents=True, exist_ok=True)
out_path = results_dir / f"{instance_stem}.json"
out_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print(f"Result written to {out_path}", flush=True)
PY
