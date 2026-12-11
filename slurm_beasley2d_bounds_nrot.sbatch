#!/bin/bash -l
#SBATCH -J 2DKP-Beasley-bounds-nrot
#SBATCH --array=0-629
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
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

python3 -E - "${SLURM_ARRAY_TASK_ID}" "${BEASLEY2D_BOUNDS_SECONDS:-3600}" \
    "${SLURM_SUBMIT_DIR}/Beasley" \
    "${SLURM_SUBMIT_DIR}/results_Beasley2D_bounds_nrot/${SLURM_ARRAY_JOB_ID}" <<'PY'
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import reproduce

base = Path(os.environ["SLURM_SUBMIT_DIR"]).resolve()
sys.path.insert(0, str(base))
import beasley2d_opt

task = int(sys.argv[1])
seconds = float(sys.argv[2])
input_dir = Path(sys.argv[3]).resolve()
output = Path(sys.argv[4]).resolve()

sets = ("ngcutfs2", "ngcutfs3", "ngcutfs1")
instances_per_set = 210
total = len(sets) * instances_per_set
if not 0 <= task < total:
    raise ValueError(f"Expected task 0-{total - 1}; got {task}")
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("BEASLEY2D_BOUNDS_SECONDS must be finite and positive")

set_index, local_index = divmod(task, instances_per_set)
set_name = sets[set_index]
instance_number = local_index + 1
name = f"{set_name}-{instance_number:03}"
source = input_dir / f"{set_name}.txt"
source_bytes = source.read_bytes()

instances = beasley2d_opt.read_instances(source)
width, height, items = instances[local_index]
if min(width, height) <= 0:
    raise ValueError(f"{name}: container dimensions must be positive")

by_type = {}
for item in items:
    key = (item["id"], item["width"], item["height"], item["profit"])
    by_type[key] = by_type.get(key, 0) + 1

boxes = []
for item_id, box_width, box_height, profit in sorted(by_type):
    copies = by_type[(item_id, box_width, box_height, profit)]
    if min(box_width, box_height, copies) <= 0 or profit < 0:
        raise ValueError(f"{name}: invalid box type values")
    boxes.append(["box", item_id + 1, box_width, box_height, 1, profit, copies])

env = reproduce.environment()
env.pop("PYTHONOPTIMIZE", None)
output.mkdir(parents=True, exist_ok=True)
runs = output / "runs"
records = {}

with tempfile.TemporaryDirectory(prefix="beasley2d_bounds_") as tmp_dir:
    root = Path(tmp_dir)
    (root / "inputs").mkdir()
    (root / "src").symlink_to(reproduce.ROOT / "src", target_is_directory=True)
    shutil.copy2(reproduce.ROOT / "worker.py", root / "worker.py")
    shutil.copy2(reproduce.ROOT / "runtime.json", root / "runtime.json")

    generated = root / "inputs" / f"{name}.3kp"
    with generated.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dim", width, height, 1])
        writer.writerows(boxes)

    for model in ("integrated", "decomposed"):
        print(f"{name}: starting {model} without rotations, {seconds:g} seconds", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(root / "worker.py"),
                "--model", model,
                "--name", name,
                "--rotate", "0",
                "--seconds", str(seconds),
                "--output-dir", str(runs),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        record = reproduce.validate_run(runs / f"{name}.rot0.{model}.json", seconds)
        if (record["name"], record["model"], record["rotations"]) != (name, model, False):
            raise ValueError(f"{name}: unexpected {model} record")
        records[model] = record

if len({(r["input_sha256"], r["initial_hash"]) for r in records.values()}) != 1:
    raise ValueError(f"{name}: mismatched inputs or initial packings")

lb_model = max(records, key=lambda model: records[model]["lower_bound"])
ub_model = min(records, key=lambda model: records[model]["upper_bound"])
lb = records[lb_model]["lower_bound"]
ub = records[ub_model]["upper_bound"]
if lb > ub:
    raise ValueError(f"{name}: inconsistent combined bounds {lb} > {ub}")

summary = {
    "instance": name,
    "source": f"Beasley/{set_name}",
    "source_instance": instance_number,
    "source_file": str(source),
    "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
    "container": [width, height],
    "item_count": len(items),
    "allow_rotations": False,
    "seconds_per_model": seconds,
    "lower_bound": lb,
    "lower_bound_model": lb_model,
    "upper_bound": ub,
    "upper_bound_model": ub_model,
    "integer_profit_upper": ub,
    "proven_optimal": lb == ub,
    "gap_percent": 100 * (ub - lb) / max(1, lb),
    "runtime_seconds": sum(record["wall_seconds"] for record in records.values()),
}

tmp = output / f"{name}.json.tmp"
tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
tmp.replace(output / f"{name}.json")
print(f"{name}: {lb} <= optimum <= {ub}", flush=True)
PY
