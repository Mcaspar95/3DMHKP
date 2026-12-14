"""Bridge the single-container GUI to the frozen, isolated EP3 worker."""
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from metaheuristics import Placement, Solution, validate_solution
from packing_bounds import prepare_instance
from packing_geometry import orientations, validate_packing
from reproduction.template.reproduce import ENVIRONMENT, FAMILIES

ROOT = Path(__file__).resolve().parent
MODELS = {"3DKP Integrated B&B": "integrated", "3DKP Decomposed B&B": "decomposed"}


def prepare_search(instance, seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Enter a positive finite time limit in seconds.")
    if instance["gamma"] != 0:
        raise ValueError("3DKP optimizes packing profit only. Set Travel multiplier to 0.")
    if instance.get("weights"):
        raise ValueError("3DKP does not enforce weight limits. Choose an unweighted instance.")
    if any(not float(p).is_integer() for p in instance["revenues"].values()):
        raise ValueError("3DKP requires integer profits.")
    payload = prepare_instance(instance)
    # Solver indices count only individually fitting items, including in fixed mode.
    ids = [i for i, dims in sorted(instance["items"].items())
           if orientations(dims, payload["container"], payload["allow_rotations"])]
    return payload, ids


def _solution(instance, payload, ids, record):
    result = record["result"]
    lower, upper = record["lower_bound"], record["upper_bound"]
    if (not record["validated"] or lower > upper or
            validate_packing(payload, result["packing"]) != lower or
            not all(c["checked"] for c in record["certificates"])):
        raise ValueError("Invalid 3DKP packing or bound certificate.")
    meta = result["stats"].get("bound_metadata", {}).get("candidates")
    if meta and (meta["backend"] != "native-cpp-gmp" or meta["families"] != FAMILIES
                 or not meta["reuse_lp"] or not meta["compact_lp"]):
        raise ValueError("Unexpected 3DKP bound settings.")
    boxes = [Placement(ids[p["item"]], tuple(p["position"]), tuple(p["dimensions"]))
             for p in result["packing"]]
    served = sorted(p.customer for p in boxes)
    selected = set(served)
    solution = Solution(
        objective=lower, revenue=lower, travel_cost=0,
        routes={1: [0, *served, 0] if served else [0]}, packing={1: boxes},
        served=served, assignment=tuple(int(i in selected) for i in sorted(instance["items"])),
        order=tuple(range(len(instance["items"]))), search_steps=record["branches"],
        solver_status=record["status"], objective_upper_bound=upper,
        relative_gap=(upper-lower)/max(1, lower), elapsed_seconds=record["wall_seconds"],
        benders_cuts=result["stats"].get("infeasibility_cuts", 0), is_feasible=True,
        initial_feasible_revenue=record["initial_lower"])
    validate_solution(instance, solution)
    return solution


def run_search(instance, model, seconds, stop, progress):
    """Run in the existing GUI background thread. Stop terminates the child."""
    payload, ids = prepare_search(instance, seconds)
    if model not in MODELS.values():
        raise ValueError("Unknown 3DKP model")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PACKING_BOUNDS_")
           and k not in ("NATIVE_BOUNDS_DEBUG", "PYTHONOPTIMIZE", "PYTHONPATH")}
    env.update(ENVIRONMENT)
    runtime = ROOT / "reproduction/bundle/runtime.json"
    if sys.platform.startswith("linux") and "PACKING_HIGHS_LIBRARY" not in env and runtime.exists():
        env["PACKING_HIGHS_LIBRARY"] = json.loads(runtime.read_text())["highs_library"]
    with tempfile.TemporaryDirectory(prefix="3dkp-gui-") as directory:
        work = Path(directory)
        # Keep the original worker's relative input, log and result layout private.
        (work / "src").symlink_to(ROOT, target_is_directory=True)
        shutil.copyfile(ROOT / "reproduction/template/worker.py", work / "worker.py")
        (work / "inputs").mkdir()
        with (work / "inputs/gui.3kp").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dim", *payload["container"]])
            for i in sorted(instance["items"]):
                writer.writerow(["box", i, *map(int, instance["items"][i]), int(instance["revenues"][i]), 1])
        rot = int(payload["allow_rotations"])
        tag = f"gui.rot{rot}.{model}"
        status = work / "runs" / (tag + ".status.json")
        cmd = [sys.executable, "-B", "worker.py", "--name", "gui", "--model", model,
               "--rotate", str(rot), "--seconds", str(seconds)]
        with (work / "worker.log").open("w") as log, subprocess.Popen(
                cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
            previous = None
            try:
                while child.poll() is None:
                    if stop.wait(.15):
                        return None
                    if status.exists():
                        event = json.loads(status.read_text()).get("event")
                        if event and event != previous:
                            progress(event)
                            previous = event
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        child.kill()
        if child.returncode:
            detail = (work / "worker.log").read_text(errors="replace").strip()[-1500:]
            raise RuntimeError(f"3DKP worker exited with code {child.returncode}. {detail}")
        record = json.loads((work / "runs" / (tag + ".json")).read_text())
        return _solution(instance, payload, ids, record)
