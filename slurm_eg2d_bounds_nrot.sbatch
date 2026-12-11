#!/bin/bash -l
#SBATCH -J 2DKP-EG2D-bounds-nrot
#SBATCH --array=0-79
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

python3 -E - "${SLURM_ARRAY_TASK_ID}" "${EG2D_BOUNDS_SECONDS:-3600}" \
    "${SLURM_SUBMIT_DIR}/Egeblad/ep2" \
    "${SLURM_SUBMIT_DIR}/results_EG2D_bounds_nrot/${SLURM_ARRAY_JOB_ID}" <<'PY'
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import reproduce

task = int(sys.argv[1])
seconds = float(sys.argv[2])
input_dir = Path(sys.argv[3]).resolve()
output = Path(sys.argv[4]).resolve()
names = [
    f"ep2-{n}-{cls}-{kind}-{percent}"
    for n in (30, 50, 100, 200)
    for cls in ("D", "S", "T", "U", "W")
    for kind in ("C", "R")
    for percent in (25, 75)
]
if not 0 <= task < len(names):
    raise ValueError(f"Expected task 0-79; got {task}")
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("EG2D_BOUNDS_SECONDS must be finite and positive")

name = names[task]
source = input_dir / f"{name}.2kp"
source_bytes = source.read_bytes()
with source.open(newline="", encoding="utf-8") as file:
    rows = list(csv.reader(file, skipinitialspace=True))
if not rows or len(rows[0]) != 3 or rows[0][0].strip() != "dim":
    raise ValueError(f"{source}: expected dim,width,height")
width, height = (int(value) for value in rows[0][1:])
if min(width, height) <= 0:
    raise ValueError(f"{source}: container dimensions must be positive")

boxes = []
seen = set()
for line, row in enumerate(rows[1:], 2):
    if len(row) != 6 or row[0].strip() != "rect":
        raise ValueError(f"{source}:{line}: expected rect,id,width,height,profit,copies")
    item_id, w, h, profit, copies = (int(value) for value in row[1:])
    if item_id in seen or min(w, h, copies) <= 0 or profit < 0:
        raise ValueError(f"{source}:{line}: duplicate ID or invalid item values")
    seen.add(item_id)
    boxes.append(["box", item_id, w, h, 1, profit, copies])
if sum(row[-1] for row in boxes) != int(name.split("-")[1]):
    raise ValueError(f"{source}: item count does not match instance name")

env = reproduce.environment()
env.pop("PYTHONOPTIMIZE", None)
output.mkdir(parents=True, exist_ok=True)
runs = output / "runs"
records = {}
# A unit-height container embeds the 2D instance in the 3D solver.
with tempfile.TemporaryDirectory(prefix="eg2d_bounds_") as tmp_dir:
    root = Path(tmp_dir)
    (root / "inputs").mkdir()
    (root / "src").symlink_to(reproduce.ROOT / "src", target_is_directory=True)
    shutil.copy2(reproduce.ROOT / "worker.py", root / "worker.py")
    shutil.copy2(reproduce.ROOT / "runtime.json", root / "runtime.json")
    with (root / "inputs" / f"{name}.3kp").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dim", width, height, 1])
        writer.writerows(boxes)
    for model in ("integrated", "decomposed"):
        print(f"{name}: starting {model} without rotations, {seconds:g} seconds", flush=True)
        subprocess.run(
            [sys.executable, str(root / "worker.py"), "--model", model, "--name", name,
             "--rotate", "0", "--seconds", str(seconds), "--output-dir", str(runs)],
            cwd=root, env=env, check=True,
        )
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
    "instance": name, "source_file": str(source),
    "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
    "container": [width, height], "item_count": sum(row[-1] for row in boxes),
    "allow_rotations": False, "seconds_per_model": seconds,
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
