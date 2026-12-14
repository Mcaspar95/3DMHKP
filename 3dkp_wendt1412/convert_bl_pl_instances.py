"""Convert the classic BL/PL 3-D knapsack files to project JSON instances."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INSTANCE_DIR = ROOT / "instances"
SOURCE_NAMES = ("BL9", "BL20", "BL25", "BL40", "PL23", "PL50")


def _values(line: str) -> list[int]:
    """Return the comma-separated integers after ``=`` (ignoring comments)."""
    line = line.split(";", 1)[0].replace("\x1a", "").strip()
    if "=" not in line:
        raise ValueError(f"Expected an assignment, got {line!r}")
    return [int(value.strip()) for value in line.split("=", 1)[1].split(",")]


def parse_classic(path: Path) -> tuple[tuple[int, int, int], dict[int, tuple[int, int, int]], dict[int, int]]:
    """Parse a ``[Problem]/[Pieces]/[Revenues]`` benchmark file."""
    container = None
    expected_count = None
    section = None
    pieces: dict[int, tuple[int, int, int]] = {}
    revenues: dict[int, int] = {}
    for raw_line in path.read_text(encoding="latin-1").splitlines():
        line = raw_line.split(";", 1)[0].replace("\x1a", "").strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].lower()
        elif section == "problem" and re.match(r"C\s*=", line, re.I):
            values = _values(line)
            if len(values) != 3:
                raise ValueError(f"Container in {path} must have three dimensions")
            container = tuple(values)
        elif section == "problem" and re.match(r"N\s*=", line, re.I):
            expected_count = _values(line)[0]
        elif section in ("pieces", "revenues"):
            key_text, _ = line.split("=", 1)
            key = int(key_text.strip())
            values = _values(line)
            if section == "pieces":
                if len(values) != 3:
                    raise ValueError(f"Piece {key} in {path} must have three dimensions")
                pieces[key] = tuple(values)
            else:
                if len(values) != 1:
                    raise ValueError(f"Revenue {key} in {path} must be scalar")
                revenues[key] = values[0]
    if container is None or expected_count is None:
        raise ValueError(f"Missing problem header in {path}")
    expected_ids = set(range(1, expected_count + 1))
    if set(pieces) != expected_ids or set(revenues) != expected_ids:
        raise ValueError(f"Expected item IDs 1..{expected_count} in {path}")
    return container, pieces, revenues


def convert(path: Path) -> dict:
    container, pieces, revenues = parse_classic(path)
    # Routing is disabled, but explicit deterministic coordinates keep the file
    # compatible with the common CVRP/3DKP loader and plotting code.
    coords = {"0": [0, 0]}
    coords.update({str(item): [item % 10, item // 10] for item in pieces})
    return {
        "name": f"{path.name} classic single-container 3DKP",
        "description": (
            "Classic orthogonal 3-D knapsack benchmark with explicit item revenues. "
            "Routing is disabled; the source defines no item weights."
        ),
        "source": path.name,
        "m": 1,
        "gamma": 0.0,
        "containers": {"1": list(container)},
        "coords": coords,
        "items": {str(key): list(value) for key, value in pieces.items()},
        "revenues": {str(key): value for key, value in revenues.items()},
        "edge_weight_rounding": "none",
    }


def main() -> None:
    for name in SOURCE_NAMES:
        source = INSTANCE_DIR / name
        destination = source.with_suffix(".json")
        destination.write_text(json.dumps(convert(source), indent=2) + "\n", encoding="utf-8")
        print(destination.relative_to(ROOT))


if __name__ == "__main__":
    main()
