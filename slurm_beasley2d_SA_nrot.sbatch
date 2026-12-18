#!/bin/bash -l
#SBATCH -J 2DKP-Beasley-anchor-SA-nrot
#SBATCH --array=0-629
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:10:00
#SBATCH --mail-type=END,FAIL
#SBATCH --constraint="EPYC_7262"

set -euo pipefail
source /home/mcaspar/3DPCPTP/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

cd "${SLURM_SUBMIT_DIR}"
export LC_ALL=C
if ! command -v cc >/dev/null 2>&1; then
    echo "Anchor SA requires a C compiler (cc)" >&2
    exit 1
fi
if [ ! -f "${SLURM_SUBMIT_DIR}/3dkp_wendt1412/native_anchor_sa/src/anchor_sa.c" ]; then
    echo "Missing native Anchor-SA sources in ${SLURM_SUBMIT_DIR}/3dkp_wendt1412" >&2
    exit 1
fi

results_dir="${SLURM_SUBMIT_DIR}/results_Beasley2D_anchor_SA_nrot/${SLURM_ARRAY_JOB_ID}"
mkdir -p "${results_dir}"

# Override with sbatch --export=ALL,BEASLEY2D_ANCHOR_SA_SECONDS=60.
python3 - "${SLURM_ARRAY_TASK_ID}" "${results_dir}" "${BEASLEY2D_ANCHOR_SA_SECONDS:-60}" <<'PY'
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from beasley2d_instances import INSTANCE_COUNT, read_instances

base = Path(os.environ["SLURM_SUBMIT_DIR"])
native_dir = base / "3dkp_wendt1412" / "native_anchor_sa"
sets = ("ngcutfs2", "ngcutfs3", "ngcutfs1")
task = int(sys.argv[1])
output_dir = Path(sys.argv[2])
seconds = float(sys.argv[3])
max_items = 4096
if not 0 <= task < len(sets) * INSTANCE_COUNT:
    raise ValueError(f"Invalid array task ID: {task}")
if not math.isfinite(seconds) or seconds <= 0:
    raise ValueError("BEASLEY2D_ANCHOR_SA_SECONDS must be finite and positive")

set_index, local_index = divmod(task, INSTANCE_COUNT)
set_name = sets[set_index]
name = f"{set_name}-{local_index + 1:03}"
source_file = base / "Beasley" / f"{set_name}.txt"
width, height, boxes = read_instances(source_file)[local_index]
if len(boxes) > max_items:
    raise ValueError(f"{name}: {len(boxes)} boxes exceed native limit {max_items}")

items = {i: (box["width"], box["height"], 1) for i, box in enumerate(boxes, 1)}
revenues = {i: box["profit"] for i, box in enumerate(boxes, 1)}


def audit(packing):
    seen = set()
    revenue = 0
    for index, box in enumerate(packing):
        customer, position, dims = box["customer"], box["position"], box["dims"]
        if customer in seen or customer not in items:
            raise ValueError("duplicate or unknown customer")
        seen.add(customer)
        if tuple(dims) != items[customer]:
            raise ValueError("changed box dimensions")
        if not all(0 <= position[a] and position[a] + dims[a] <= (width, height, 1)[a]
                   for a in range(3)):
            raise ValueError("wall violation")
        for other in packing[index + 1:]:
            q, e = other["position"], other["dims"]
            if not any(position[a] + dims[a] <= q[a] or q[a] + e[a] <= position[a]
                       for a in range(3)):
                raise ValueError("overlap")
        revenue += revenues[customer]
    return revenue


seed = 30_000_000 + task
source = native_dir / "src" / "anchor_sa.c"
source_hash = hashlib.sha256()
for file in sorted((native_dir / "src").glob("*.h")) + [source]:
    source_hash.update(file.name.encode("utf-8"))
    source_hash.update(file.read_bytes())

with tempfile.TemporaryDirectory(prefix="beasley2d_anchor_") as work:
    work = Path(work)
    executable = work / "anchor_sa"
    subprocess.run([
        "cc", "-O3", "-std=c99", "-ffp-contract=off", f"-DMAX_N={max_items}",
        str(source), "-lm", "-o", str(executable),
    ], check=True)
    native_input = work / "input.txt"
    with native_input.open("w", encoding="utf-8") as file:
        file.write(f"{len(items)} {width} {height}\n")
        for customer, (w, h, _) in items.items():
            file.write(f"{customer} {w} {h} {revenues[customer]}\n")
    native_output = work / "run"
    started = time.monotonic()
    subprocess.run([
        str(executable), "--input", str(native_input), "--output", str(native_output),
        "--seed", str(seed), "--seconds", str(seconds), "--no-rotations",
    ], check=True)
    wall_seconds = time.monotonic() - started
    native = json.loads((native_output / "result.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in
              (native_output / "history.jsonl").read_text(encoding="utf-8").splitlines()]

if (native.get("status") != "complete" or native.get("dimensions") != 2
        or native.get("rotations") is not False or not native.get("packing_audit")):
    raise ValueError(f"{name}: unexpected native result")
history = [{"seconds": event["seconds"], "value": event["best"]}
           for event in events if event["kind"] in ("initial", "improvement", "repair_improvement")]
if not history or history[-1]["value"] != native["revenue"]:
    raise ValueError(f"{name}: native history does not match final revenue")
packing = native["packing"]
if audit(packing) != native["revenue"]:
    raise ValueError(f"{name}: audited packing profit does not match the SA solution")

result = {
    "instance": name,
    "instance_name": name,
    "source": f"Beasley/{set_name}",
    "source_instance": local_index + 1,
    "source_file": str(source_file),
    "solver": "3dkp_wendt1412.native_anchor_sa (standalone)",
    "status": "complete",
    "value_mode": "flat",
    "allow_rotations": False,
    "container": [width, height, 1],
    "item_count": len(items),
    "value": native["revenue"],
    "runtime_seconds": native["elapsed_seconds"],
    "process_wall_seconds": wall_seconds,
    "setup_seconds": native["setup_seconds"],
    "time_limit_seconds": seconds,
    "best_found_seconds": history[-1]["seconds"],
    "iterations": native["steps"],
    "population_size": 1,
    "cotrans_probability": 0.0,
    "schedule": native["annealing_policy"],
    "final_temperature": native["final_temperature"],
    "acceptance_rate": native["accepted"] / native["steps"] if native["steps"] else None,
    "projection": native["projection"],
    "native_source_sha256": source_hash.hexdigest(),
    "native_max_items": max_items,
    "seed": seed,
    "verification": "ok",
    "history": history,
    "packing": {"1": packing},
}
output = output_dir / f"{name}.json"
tmp = output.with_suffix(output.suffix + ".tmp")
tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
tmp.replace(output)
print(f"Result written to {output}: value={native['revenue']}", flush=True)
PY
