"""GPU rotation proposals shared by single-box and force SA."""
from functools import lru_cache
import mlx.core as mx
from mlx_relaxation import _penalized_energy, _boundary_distance


@lru_cache(maxsize=16)
def rotation_step(mode, penalty_mode, clip_bounds, boundary_strength):
    def step(p, d, profits, containers, active, energy, selected, choice, uniform, temperature, penalty):
        # Repeated dimensions give each distinct orientation the same multiplicity.
        permutations = mx.array([[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]])
        options = mx.take(d, permutations, axis=-1)
        valid = mx.any(options != d[..., None, :], axis=-1)
        count = mx.sum(valid, axis=-1)
        rank = mx.floor(choice * mx.maximum(count, 1)).astype(mx.int32)
        index = mx.argmax((mx.cumsum(valid.astype(mx.int32), axis=-1) > rank[..., None]) & valid, axis=-1)
        proposed_d = mx.take_along_axis(options, index[..., None, None], axis=2).squeeze(2)
        selected = selected & active & (count > 0)
        proposed_d = mx.where(selected[..., None], proposed_d, d)
        proposed_p = p
        if clip_bounds:
            clipped = mx.minimum(mx.maximum(p, 0), mx.maximum(containers[:, None, :] - proposed_d, 0))
            proposed_p = mx.where(selected[..., None], clipped, p)
        if mode == 'box':
            from mlx_force_sa import _local_energy, _profit_box_delta
            if penalty_mode == 'profit':
                delta = _profit_box_delta(p, proposed_p, d, profits, active, active, containers, proposed_d)
            else:
                delta = (_local_energy(proposed_p, proposed_d, profits, active, p, active, containers, penalty, d)
                         - _local_energy(p, d, profits, active, p, active, containers, penalty))
            delta += boundary_strength * (_boundary_distance(proposed_p, proposed_d, containers)
                                           - _boundary_distance(p, d, containers)) * active
            accept = selected & ((delta <= 0) | (uniform < mx.exp(-delta / mx.maximum(temperature, 1e-12))))
            p = mx.where(accept[..., None], proposed_p, p)
            d = mx.where(accept[..., None], proposed_d, d)
            energy = _penalized_energy(p, d, profits, active, containers, penalty, penalty_mode, boundary_strength)
        else:
            proposed_energy = _penalized_energy(proposed_p, proposed_d, profits, active, containers, penalty, penalty_mode, boundary_strength)
            delta = proposed_energy - energy
            accept = (delta <= 0) | (uniform[:, 0] < mx.exp(-delta / mx.maximum(temperature, 1e-12)))
            p = mx.where(accept[:, None, None], proposed_p, p)
            d = mx.where(accept[:, None, None], proposed_d, d)
            energy = mx.where(accept, proposed_energy, energy)
        return p, d, energy
    return mx.compile(step)


def rotation_randoms(seed, steps, population, count, probability, single):
    keys = mx.random.split(mx.random.key(seed ^ 39117), 4)
    shape = (steps, population, count)
    if single:
        indices = mx.random.randint(0, count, shape=(steps,population), key=keys[0])
        attempt = mx.random.uniform(shape=(steps,population), key=keys[1]) < probability
        selected = (mx.arange(count) == indices[..., None]) & attempt[..., None]
    else:
        selected = mx.random.uniform(shape=shape, key=keys[0]) < probability
    return selected, mx.random.uniform(shape=shape,key=keys[2]), mx.random.uniform(shape=shape,key=keys[3])
