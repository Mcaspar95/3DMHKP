"""Standalone rectangular and cuboid inputs for audits and exchange repair."""
from itertools import permutations
from pathlib import Path


def read_records(path):
    words = list(map(int, Path(path).read_text().split()))
    if not words or not 1 <= words[0] <= 1024:
        raise ValueError("Expected 1 to 1024 items")
    n = words[0]
    if len(words) == 3+4*n:
        cap = [*words[1:3], 1]
        rows = [[*words[i:i+3], 1, words[i+3]] for i in range(3, len(words), 4)]
    elif len(words) == 4+5*n:
        cap = words[1:4]
        rows = [words[i:i+5] for i in range(4, len(words), 5)]
    else:
        raise ValueError("Expected complete 2D or 3D records")
    if len({r[0] for r in rows}) != n:
        raise ValueError("Duplicate customer ID")
    return cap, rows, cap[2] == 1 and all(r[3] == 1 for r in rows)


def orientations(dims, planar):
    return [d for d in dict.fromkeys(permutations(dims)) if not planar or d[2] == 1]
