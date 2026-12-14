"""Exact int32 batched packing-DAG evaluation on MLX/Metal.

Prototype decoder only: no change to the production SA proposal/acceptance policy.
A batch can contain independent chain states or speculative candidate graphs.
"""
from functools import lru_cache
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


@lru_cache(maxsize=None)
def _metal_kernel(n):
    import mlx.core as mx
    width = max(32, 1 << (n - 1).bit_length())
    if width > 256:
        raise ValueError('Prototype Metal kernel supports at most 256 boxes')
    source = r'''
        uint j = thread_position_in_threadgroup.x;
        uint batch = threadgroup_position_in_grid.x;
        uint axis = threadgroup_position_in_grid.y;
        threadgroup int dist[WIDTH];
        threadgroup int next_dist[WIDTH];
        threadgroup int changed[WIDTH];
        dist[j] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int any_change = 0;
        for (int round = 0; round < N; ++round) {
            int best = 0;
            if (j < N) {
                for (int i = 0; i < N; ++i) {
                    if (adj[(batch*N + i)*N + j] == int(axis + 1)) {
                        best = max(best, dist[i] + dims[i*3 + axis]);
                    }
                }
            }
            next_dist[j] = best;
            changed[j] = (best != dist[j]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            any_change = 0;
            for (int i = 0; i < N; ++i) any_change |= changed[i];
            dist[j] = next_dist[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!any_change) break;
        }
        if (j < N) positions[(batch*N + j)*3 + axis] = dist[j];
        if (j == 0) acyclic[batch*3 + axis] = !any_change;
    '''
    kernel = mx.fast.metal_kernel(name=f'packing_dag_{n}', input_names=['adj','dims'],
        output_names=['positions','acyclic'], source=source)
    return kernel, width


@lru_cache(maxsize=None)
def _tensor_kernel(n):
    import mlx.core as mx
    def relax(adj, dims):
        mask = adj[:, None, :, :] == mx.arange(1, 4)[None, :, None, None]
        size = mx.transpose(dims)[None, :, :]
        dist = mx.zeros((adj.shape[0], 3, n), dtype=mx.int32)
        for _ in range(n):
            values = mx.where(mask, (dist + size)[:, :, :, None], 0)
            next_dist = mx.max(values, axis=2)
            acyclic = mx.all(next_dist == dist, axis=2)
            dist = next_dist
        return mx.transpose(dist, (0, 2, 1)), acyclic
    return mx.compile(relax)


class MLXGraphBatch:
    def __init__(self, dimensions, states):
        matrices = encode_states(dimensions, states)
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError('MLX graph evaluation requires a Metal GPU')
        self.mx, self.n, self.batch = mx, len(dimensions), len(states)
        with mx.stream(mx.gpu):
            self.adj = mx.array(matrices, dtype=mx.int32)
            self.dims = mx.array(dimensions, dtype=mx.int32)
            mx.eval(self.adj, self.dims)

    def decode(self, backend='metal'):
        """Return device-resident positions and per-graph feasibility flags.

        Coordinates of cyclic graphs are undefined and must not be used.
        Acyclicity alone does not imply fit within the container.
        """
        mx = self.mx
        with mx.stream(mx.gpu):
            if backend == 'metal':
                kernel, width = _metal_kernel(self.n)
                positions, acyclic = kernel(inputs=[self.adj,self.dims],
                    template=[('N', self.n), ('WIDTH', width)],
                    grid=(self.batch*width,3,1), threadgroup=(width,1,1),
                    output_shapes=[(self.batch,self.n,3),(self.batch,3)],
                    output_dtypes=[mx.int32,mx.int32])
                return positions, mx.all(acyclic != 0, axis=1)
            if backend == 'tensor':
                positions, acyclic = _tensor_kernel(self.n)(self.adj,self.dims)
                return positions, mx.all(acyclic, axis=1)
            raise ValueError('backend must be metal or tensor')

    def evaluate(self, container, profits, backend='metal'):
        """Decode and score feasible inside subsets, retaining outputs on GPU."""
        mx = self.mx
        if (len(profits) != self.n or len(container) != 3
                or any(not math.isfinite(v) or v != int(v) or not 0 <= v < 2**31
                       for v in (*container, *profits))
                or sum(profits) >= 2**31):
            raise ValueError('Scoring requires nonnegative int32 capacities/profits and bounded total profit')
        with mx.stream(mx.gpu):
            positions, valid = self.decode(backend)
            # Subtraction avoids overflow from adding dimensions to cyclic distances.
            limits = mx.array(container, dtype=mx.int32) - self.dims
            inside = mx.all(positions <= limits, axis=2) & valid[:, None]
            scores = mx.sum(mx.where(inside,mx.array(profits,dtype=mx.int32),0),axis=1)
            return positions, valid, scores
