"""Standalone runners for the constructive heuristics used by the solvers."""

from rotation_policy import rotation_policy
import math
import random
import shutil
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from metaheuristics import (Candidate, Decoder, _initial_candidate, _best_initial,
                            _seed_genome_from_greedy, validate_solution)


HEURISTICS = {
    "Constructive knapsack": "Original baseline: best greedy order; bounded branch-and-bound for pools of at most 14 items.",
    "Greedy revenue": "Corner placement in descending revenue order; tries every orientation.",
    "Greedy revenue / volume": "Corner placement in descending revenue per volume order.",
    "Greedy revenue / weight": "Corner placement in descending revenue per weight order.",
    "Greedy volume": "Corner placement in descending volume order.",
    "AnchorRepair constructive seed": "The former SA baseline, encoded as anchors and passed through anchor repair.",
    "Sequence-triple constructive seed": "Constructive knapsack packing translated into a sequence-triple genome and decoded.",
    "Best of 12 initial candidates": "Existing GA/Tabu initializer: 12 candidates, including a constructive sequence-triple seed.",
    "VLSI greedy density": "VLSI profit/volume seed with compaction and refill; no annealing.",
    "VLSI greedy profit": "VLSI total-profit seed with compaction and refill; no annealing.",
    **{f"Historical HEUR{i}": description + " Requires integer revenues and dimensions; weight capacity is unsupported."
       for i, description in enumerate((
           "Original C greedy revenue-density packing.",
           "Original C greedy total-revenue packing.",
           "Original C layer packing with volume priorities (Gehring/Menschner/Meyer).",
           "Original C layer packing with revenue priorities."), 1)},
}


def run_heuristic(instance, name, seed=42, *, deadline=None, allow_rotations=None):
    """Return a validated solution, timing the complete constructor (including setup).

    Greedy variants share the original randomized vehicle partition for a given
    seed. Seed adapters retain their solver's original initialization behavior.
    """
    instance = rotation_policy(instance, allow_rotations)
    if name not in HEURISTICS:
        raise ValueError(f"Unknown heuristic: {name}")
    started = time.perf_counter()
    rng = random.Random(seed)
    decoder = Decoder(instance)
    if name == "AnchorRepair constructive seed":
        from anchor_sa import AnchorDecoder, _constructive_state
        anchor = AnchorDecoder(instance)
        result = anchor.decode(_constructive_state(anchor, rng))
    elif name.startswith("VLSI greedy"):
        from vlsi_sa import vlsi_blend_simulated_annealing
        result = vlsi_blend_simulated_annealing(
            instance, iterations=0, population_size=1, seed=seed,
            greedy_density_init=name.endswith("density"),
            greedy_profit_init=name.endswith("profit"))
    elif name == "Best of 12 initial candidates":
        result = decoder.decode(_best_initial(decoder, rng))
    else:
        initial = _initial_candidate(decoder, rng)
        candidate = Candidate(initial.assignment, initial.order)
        if name == "Constructive knapsack":
            result = decoder.decode(candidate, deadline=deadline)
        elif name == "Sequence-triple constructive seed":
            result = decoder.decode(_seed_genome_from_greedy(candidate, decoder, rng))
        else:
            pools = {v: [c for j, c in enumerate(decoder.customers)
                         if candidate.assignment[j] == v]
                     for v in range(1, decoder.m + 1)}
            if name.startswith("Historical"):
                packing = _historical(instance, name.split()[-1], pools)
            else:
                revenue = instance['revenues']
                volume = lambda c: math.prod(instance['items'][c])
                weights = instance.get('weights', {})
                keys = {
                    "Greedy revenue": lambda c: (-revenue[c], c),
                    "Greedy revenue / volume": lambda c: (-revenue[c] / volume(c), -revenue[c], c),
                    "Greedy revenue / weight": lambda c: (-revenue[c] / max(weights.get(c, 0), 1e-12), -revenue[c], c),
                    "Greedy volume": lambda c: (-volume(c), -revenue[c], c),
                }
                packing = {v: decoder._greedy_pack(sorted(pool, key=keys[name]),
                                                   instance['vehicles'][v])
                           for v, pool in pools.items()}
            result = decoder._finish_decode(candidate, {v: [0] for v in pools}, packing)
    validate_solution(instance, result)
    return replace(result, elapsed_seconds=time.perf_counter() - started)


def _historical(instance, name, pools):
    from compare_knapsack_heuristics import (_portable_sources, _write_problem,
                                             _last_ga_packing)
    if instance.get('weight_capacity') is not None:
        raise ValueError("Historical HEUR1–4 do not support weight capacity")
    if any(not float(d).is_integer() for dims in
           [*instance['items'].values(), *instance['vehicles'].values()] for d in dims):
        raise ValueError("Historical HEUR1–4 require integer dimensions")
    compiler = shutil.which('cc')
    if compiler is None:
        raise RuntimeError("Historical HEUR1–4 require a C compiler (cc)")
    packing = {}
    with tempfile.TemporaryDirectory(prefix='constructive-heuristics-') as directory:
        workdir = Path(directory)
        executable = _portable_sources(workdir, compiler, instance.get("allow_rotations", True))[name]
        for vehicle, pool in pools.items():
            if not pool:
                packing[vehicle] = []
                continue
            _write_problem(workdir / 'prob', instance, pool, instance['vehicles'][vehicle])
            output = subprocess.run([str(executable)], cwd=workdir, check=True,
                                    capture_output=True, text=True, timeout=60).stdout
            packing[vehicle] = _last_ga_packing(output, pool)
    return packing
