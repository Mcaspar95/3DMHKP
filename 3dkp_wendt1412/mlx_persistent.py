"""Exact integer collision batches for geometry-preserving persistent repair.

Only feasibility is offloaded. Python retains the original exact volume and
lexicographic tie breaks (float32 volume ranking would change the neighborhood).
"""
import math
import time


class MLXInsertion:
    def __init__(self):
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError('Persistent MLX repair requires a Metal GPU')
        self.mx = mx
        self.stats = dict(calls=0, batches=0, candidate_tests=0, pair_tests=0,
                          seconds=0., unsupported=0, deadline_exits=0)

        def feasible(points, dims, starts, ends, active, container):
            upper = points[None, :, :] + dims[:, None, :]
            inside = mx.all(upper <= container, axis=-1)
            overlap = mx.all(
                (points[None, :, None, :] < ends[None, None, :, :])
                & (starts[None, None, :, :] < upper[:, :, None, :]), axis=-1)
            return inside & ~mx.any(overlap & active[None, None, :], axis=-1)

        # Explicit GPU placement, even when a caller changes MLX's default device.
        self.kernel = mx.compile(feasible)

    @staticmethod
    def supported(container, orientations, packing):
        # int32 arithmetic is exact, including sums of a point and an item edge.
        # Fractional warm starts and huge coordinates use the original CPU path.
        values = [*container, *(x for d in orientations for x in d),
                  *(x for p in packing for x in (*p.position, *p.dims))]
        return all(math.isfinite(x) and x == int(x) and 0 <= x <= 2**29
                   for x in values)

    def best(self, points, orientations, packing, container, deadline):
        result = self.best_many(points, [(0, orientations)], packing, container, deadline)
        return None if result is None else result[1:]

    def best_many(self, points, choices, packing, container, deadline):
        """Return the first insertable customer, with its exact best placement.

        Later customers share the same broadcast against retained obstacles.
        The caller commits one insertion and re-evaluates the remaining queue.
        """
        mx = self.mx
        started = time.monotonic()
        self.stats['calls'] += 1
        try:
            if started >= deadline:
                self.stats['deadline_exits'] += 1
                return None
            count = len(packing)
            padded = 1 << (max(1, count)-1).bit_length()
            starts = [p.position for p in packing] + [(0, 0, 0)] * (padded-count)
            ends = [tuple(p.position[a]+p.dims[a] for a in range(3)) for p in packing]
            ends += [(0, 0, 0)] * (padded-count)
            extent = tuple(max((p.position[a]+p.dims[a] for p in packing), default=0)
                           for a in range(3))
            # Bound the broadcast tensor and bucket shapes to reuse compilation.
            point_bucket = 1 << (max(1, len(points))-1).bit_length()
            choice_bucket = 1 << (len(choices)-1).bit_length()
            rows = 6*choice_bucket
            chunk = min(1024, point_bucket, max(1, 1048576 // (rows*padded)))
            chunk = 1 << (chunk.bit_length()-1)
            dims = []
            for _, orientations in choices:
                dims.extend(list(orientations) + [orientations[0]] * (6-len(orientations)))
            dims.extend([dims[0]] * (rows-len(dims)))
            best = None
            with mx.stream(mx.gpu):
                arrays = (mx.array(dims, dtype=mx.int32), mx.array(starts, dtype=mx.int32),
                          mx.array(ends, dtype=mx.int32), mx.arange(padded) < count,
                          mx.array(container, dtype=mx.int32))
                for offset in range(0, len(points), chunk):
                    if time.monotonic() >= deadline:
                        self.stats['deadline_exits'] += 1
                        break
                    part = points[offset:offset+chunk]
                    padded_points = part + [(0, 0, 0)] * (chunk-len(part))
                    mask = self.kernel(mx.array(padded_points, dtype=mx.int32), *arrays)
                    flags = mask.tolist()  # One synchronization for the whole batch.
                    self.stats['batches'] += 1
                    tests = sum(len(ori) for _, ori in choices)*len(part)
                    self.stats['candidate_tests'] += tests
                    self.stats['pair_tests'] += tests*count
                    for index, (customer, orientations) in enumerate(choices):
                        if best is not None and index > best[0][0]:
                            break
                        for d, legal in zip(orientations, flags[index*6:index*6+6]):
                            for pos, valid in zip(part, legal):
                                if not valid:
                                    continue
                                score = (index, math.prod(max(extent[a], pos[a]+d[a]) for a in range(3)),
                                         pos[2], pos[1], pos[0], d)
                                if best is None or score < best[0]:
                                    best = score, customer, pos, d
            return None if best is None else best[1:]
        finally:
            self.stats['seconds'] += time.monotonic()-started
