"""Integer graph validation extracted from the CPU initializer path."""
import math

def encode_states(dimensions, states):
    """Return dense directed axis labels; input graph validity is checked by GPU."""
    n = len(dimensions)
    if not n or any(len(d) != 3 for d in dimensions):
        raise ValueError('Require at least one box and three dimensions per box')
    if any(not math.isfinite(v) or v != int(v) or v <= 0 for d in dimensions for v in d):
        raise ValueError('GPU graph kernels require positive integer dimensions')
    if any(n * max(d[a] for d in dimensions) >= 2**31 for a in range(3)):
        raise ValueError('Potential int32 overflow during cyclic-graph detection')
    if not states:
        raise ValueError('Empty graph batch')
    matrices = []
    for edges in states:
        matrix = [[0] * n for _ in range(n)]
        pairs = set()
        for u, v, axis in edges:
            if not (0 <= u < n and 0 <= v < n and u != v and axis in (0, 1, 2)):
                raise ValueError('Invalid directed separation')
            pair = (min(u, v), max(u, v))
            if pair in pairs:
                raise ValueError('Multiple separations for the same pair')
            pairs.add(pair)
            matrix[u][v] = axis + 1
        if len(pairs) != n * (n - 1) // 2:
            raise ValueError('Require one separation per unordered pair')
        matrices.append(matrix)
    return matrices

