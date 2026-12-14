"""GPU archive of complete feasible layouts; host validates before publishing."""
import mlx.core as mx


class FeasibleArchive:
    def __init__(self, positions, dimensions, active):
        self.positions = positions
        self.dimensions = dimensions
        self.active = mx.zeros_like(active)
        self.revenue = mx.zeros((positions.shape[0],), dtype=mx.float32)

    def update(self, p, d, active, profits, containers):
        # Geometric tests, not an inference from rounded penalized energy.
        inside = mx.all((p >= 0) & (p <= containers[:, None, :] - d), axis=-1)
        lengths = mx.minimum(p[:, :, None, :] + d[:, :, None, :],
                             p[:, None, :, :] + d[:, None, :, :]) - mx.maximum(p[:, :, None, :], p[:, None, :, :])
        n = p.shape[1]
        pairs = (mx.arange(n)[:, None] < mx.arange(n)[None, :])[None, :, :]
        collision = mx.all(lengths > 0, axis=-1) & active[:, :, None] & active[:, None, :] & pairs
        feasible = mx.all(inside | ~active, axis=1) & ~mx.any(collision, axis=(1, 2))
        revenue = mx.sum(profits * active, axis=1)
        improve = feasible & (revenue > self.revenue)
        self.positions = mx.where(improve[:, None, None], p, self.positions)
        self.dimensions = mx.where(improve[:, None, None], d, self.dimensions)
        self.active = mx.where(improve[:, None], active, self.active)
        self.revenue = mx.where(improve, revenue, self.revenue)

    def export(self):
        mx.eval(self.positions, self.dimensions, self.active, self.revenue)
        return self.positions.tolist(), self.dimensions.tolist(), self.active.tolist()
