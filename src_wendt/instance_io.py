"""Read and validate JSON instances for the 3DKP-CVRP solvers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]
DEFAULT_INSTANCE_PATH = Path(__file__).with_name("instances") / "trickpack_first11.json"


def load_instance(path: PathLike, m: Optional[int] = None,
                  gamma: Optional[float] = None) -> dict:
    """Load an instance, converting JSON keys and constructing travel costs.

    ``m`` and ``gamma`` override the values in the file when supplied.
    Distances are Euclidean and multiplied by gamma.
    """
    source = Path(path).expanduser()
    with source.open(encoding="utf-8") as handle:
        raw = json.load(handle)

    try:
        coords = {int(i): tuple(value) for i, value in raw["coords"].items()}
        items = {int(i): tuple(value) for i, value in raw["items"].items()}
        revenues = {int(i): float(value) for i, value in raw["revenues"].items()}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid instance structure in {source}: {exc}") from exc

    try:
        if "containers" in raw:
            vehicles = {int(k): tuple(value) for k, value in raw["containers"].items()}
            if not vehicles:
                raise ValueError("containers must not be empty")
            expected = set(range(1, len(vehicles) + 1))
            if set(vehicles) != expected:
                raise ValueError("container IDs must be consecutive starting at 1")
            if m is not None and int(m) != len(vehicles):
                raise ValueError(
                    f"m override {m} conflicts with {len(vehicles)} explicitly enumerated containers"
                )
            vehicle_count = len(vehicles)
        else:
            container = tuple(raw["container"])
            vehicle_count = int(raw.get("m", 1) if m is None else m)
            vehicles = {k: container for k in range(1, vehicle_count + 1)}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid container structure in {source}: {exc}") from exc

    customers = set(items)
    if 0 not in coords:
        raise ValueError("coords must contain depot 0")
    if customers != set(revenues):
        raise ValueError("items and revenues must contain the same customer IDs")
    if not customers.issubset(coords):
        raise ValueError("every customer must have coordinates")
    if any(len(container) != 3 or any(x <= 0 for x in container)
           for container in vehicles.values()):
        raise ValueError("every container must contain three positive dimensions")
    if any(len(dims) != 3 or any(x <= 0 for x in dims) for dims in items.values()):
        raise ValueError("every item must contain three positive dimensions")
    weights = {int(i): float(value) for i, value in raw.get("weights", {}).items()}
    if weights and set(weights) != customers:
        raise ValueError("weights must contain every customer ID")
    if any(value < 0 for value in weights.values()):
        raise ValueError("weights must be non-negative")
    weight_capacity = raw.get("weight_capacity", raw.get("capacity_per_tour"))
    if weights and (weight_capacity is None or float(weight_capacity) <= 0):
        raise ValueError("a positive weight_capacity is required when weights are present")

    travel_multiplier = float(raw.get("gamma", 1.0) if gamma is None else gamma)
    if vehicle_count < 1:
        raise ValueError("m must be positive")
    if travel_multiplier < 0:
        raise ValueError("gamma must be non-negative")

    nodes = [0] + sorted(customers)
    rounding = raw.get("edge_weight_rounding", "none")
    if rounding not in ("none", "nearest_integer"):
        raise ValueError("edge_weight_rounding must be 'none' or 'nearest_integer'")

    def distance(i, j):
        value = math.dist(coords[i], coords[j])
        # TSPLIB EUC_2D: nint(x) = floor(x + 0.5), not Python's bankers' round.
        return math.floor(value + 0.5) if rounding == "nearest_integer" else value

    costs = {(i, j): travel_multiplier * distance(i, j)
             for i in nodes for j in nodes if i != j}
    return {
        "name": raw.get("name", source.stem),
        "source": str(source.resolve()),
        "n": len(customers),
        "m": vehicle_count,
        "coords": coords,
        "vehicles": vehicles,
        "items": items,
        "revenues": revenues,
        "costs": costs,
        "tightness": raw.get("tightness"),
        "capacity_per_tour": raw.get("capacity_per_tour"),
        "weights": weights,
        "weight_capacity": None if weight_capacity is None else float(weight_capacity),
        "gamma": travel_multiplier,
        "edge_weight_rounding": rounding,
        "reference_routes": raw.get("reference_routes"),
        "known_optimal_cost": raw.get("known_optimal_cost"),
    }
