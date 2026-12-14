"""Convert the typed Mohanty data into enumerated 3DKP-CVRP JSON files."""

from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path


SOURCE_DIR = Path(__file__).with_name("instances") / "Mohanty-instances"
COORDINATE_SEED = 42


def parse_typed_instance(path: Path) -> tuple[list[list[float]], list[list[int]]]:
    sections: dict[str, list[list[float]]] = {"BOXES": [], "CONTAINERS": []}
    section = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line in sections:
            section = line
            continue
        if section is None:
            raise ValueError(f"Data outside a section in {path}: {raw_line}")
        sections[section].append([float(value) for value in line.split()])
    return sections["BOXES"], sections["CONTAINERS"]


def convert(path: Path, rng: random.Random) -> dict:
    box_types, container_types = parse_typed_instance(path)
    items: dict[str, list[int]] = {}
    revenues: dict[str, float] = {}
    weights: dict[str, int] = {}
    item_type_by_id: dict[str, int] = {}
    item_id = 1
    for type_id, count, length, width, height, value_multiplier in box_types:
        dims = [int(length), int(width), int(height)]
        volume = dims[0] * dims[1] * dims[2]
        for _ in range(int(count)):
            key = str(item_id)
            items[key] = dims
            revenues[key] = volume * value_multiplier
            weights[key] = volume
            item_type_by_id[key] = int(type_id)
            item_id += 1

    containers: dict[str, list[int]] = {}
    container_type_by_id: dict[str, int] = {}
    container_id = 1
    for type_id, count, length, width, height in container_types:
        dims = [int(length), int(width), int(height)]
        for _ in range(int(count)):
            key = str(container_id)
            containers[key] = dims
            container_type_by_id[key] = int(type_id)
            container_id += 1

    used = {(50, 50)}
    coords: dict[str, list[int]] = {"0": [50, 50]}
    for key in items:
        coordinate = (rng.randint(0, 100), rng.randint(0, 100))
        while coordinate in used:
            coordinate = (rng.randint(0, 100), rng.randint(0, 100))
        used.add(coordinate)
        coords[key] = list(coordinate)

    return {
        "name": f"Mohanty {int(path.stem[-2:])} (fully enumerated)",
        "description": (
            "Every box and container copy is explicitly enumerated. Item profit is "
            "volume times its source value multiplier; item weight equals volume."
        ),
        "source": path.name,
        "coordinate_seed": COORDINATE_SEED,
        "m": len(containers),
        "gamma": 1.0,
        "containers": containers,
        "container_type_by_id": container_type_by_id,
        "coords": coords,
        "items": items,
        "item_type_by_id": item_type_by_id,
        "revenues": revenues,
        "weights": weights,
        "weight_capacity": sum(weights.values()),
        "edge_weight_rounding": "none",
    }


def single_container_variants(instance: dict) -> dict[str, dict]:
    """Split Mohanty 16 into independent pure-3DKP benchmarks."""
    variants = {}
    for suffix, container_id in zip(("a", "b", "c"), ("1", "2", "3")):
        variant = deepcopy(instance)
        variant["name"] = f"Mohanty 16{suffix} (single container {container_id})"
        variant["description"] = (
            f"Independent pure 3DKP benchmark derived from Mohanty 16 using "
            f"container {container_id} and the complete original item pool. "
            "Items may therefore be selected independently in 16a, 16b, and 16c."
        )
        variant["derived_from"] = "instance16.json"
        variant["m"] = 1
        variant["gamma"] = 0.0
        variant["containers"] = {"1": instance["containers"][container_id]}
        variant["container_type_by_id"] = {
            "1": instance["container_type_by_id"][container_id]
        }
        variants[suffix] = variant
    return variants


def main() -> None:
    rng = random.Random(COORDINATE_SEED)
    for source in sorted(SOURCE_DIR.glob("instance*.txt")):
        destination = source.with_suffix(".json")
        instance = convert(source, rng)
        destination.write_text(json.dumps(instance, indent=2) + "\n", encoding="utf-8")
        if source.stem == "instance16":
            for suffix, variant in single_container_variants(instance).items():
                target = source.with_name(f"instance16{suffix}.json")
                target.write_text(json.dumps(variant, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
