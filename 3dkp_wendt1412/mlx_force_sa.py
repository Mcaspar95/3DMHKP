"""Parallel overlap-force proposals with collective or frozen-neighbor acceptance."""
from functools import lru_cache
import mlx.core as mx
from mlx_relaxation import _penalized_energy, _boundary_distance


def _pair_volumes(p, d, q, neighbor_dims=None):
    neighbor_dims = d if neighbor_dims is None else neighbor_dims
    lengths = mx.maximum(0.0, mx.minimum(p[:, :, None, :] + d[:, :, None, :],
        q[:, None, :, :] + neighbor_dims[:, None, :, :]) - mx.maximum(p[:, :, None, :], q[:, None, :, :]))
    return mx.prod(lengths, axis=-1)


def _local_energy(p, d, profits, active, neighbors, neighbor_active, containers, penalty, neighbor_dims=None):
    n = p.shape[1]
    pairs = (mx.arange(n)[:, None] != mx.arange(n)[None, :])[None, :, :]
    collision = mx.sum(_pair_volumes(p, d, neighbors, neighbor_dims) * pairs * neighbor_active[:, None, :], axis=-1)
    inside = mx.prod(mx.maximum(0.0, mx.minimum(p+d, containers[:, None, :])
                               - mx.maximum(p, 0.0)), axis=-1)
    outside = mx.maximum(0.0, mx.prod(d, axis=-1) - inside)
    return active * (penalty * (collision + outside) - profits)


def _profit_box_delta(p, proposed, d, profits, active, selected, containers, proposed_dims=None):
    """Exact total-energy delta for each isolated box proposal, in O(N^2).

    Include neighbors whose violation status changes when just this box moves.
    """
    proposed_dims = d if proposed_dims is None else proposed_dims
    n = p.shape[1]
    offdiag = (mx.arange(n)[:, None] != mx.arange(n)[None, :])[None, :, :]
    old_pairs = (_pair_volumes(p, d, p) > 0) & offdiag & active[:, :, None] & active[:, None, :]
    new_pairs = (_pair_volumes(proposed, proposed_dims, p, d) > 0) & offdiag & selected[:, :, None] & active[:, None, :]
    counts = mx.sum(old_pairs.astype(mx.int32), axis=-1)
    outside = mx.any((p < 0) | (p+d > containers[:, None, :]), axis=-1)
    proposed_outside = mx.any((proposed < 0) | (proposed+proposed_dims > containers[:, None, :]), axis=-1)
    old_bad = outside | (counts > 0)
    new_bad = proposed_outside | mx.any(new_pairs, axis=-1)
    own_delta = profits * (selected * (new_bad.astype(mx.float32)-1)
                          - active * (old_bad.astype(mx.float32)-1))
    # Row i gives all neighbors' statuses when only proposal i is applied.
    neighbor_counts = counts[:, None, :] - old_pairs.astype(mx.int32) + new_pairs.astype(mx.int32)
    neighbor_bad = outside[:, None, :] | (neighbor_counts > 0)
    external_delta = mx.sum((neighbor_bad.astype(mx.float32)-old_bad[:, None, :].astype(mx.float32))
                           * profits[:, None, :] * active[:, None, :] * offdiag, axis=-1)
    return own_delta + external_delta


def _forces(p, d, active, containers=None):
    delta = (p + d/2)[:, :, None, :] - (p + d/2)[:, None, :, :]
    depth = mx.minimum(p[:, :, None, :] + d[:, :, None, :],
                       p[:, None, :, :] + d[:, None, :, :]) - mx.maximum(p[:, :, None, :], p[:, None, :, :])
    n = p.shape[1]
    i, j = mx.arange(n)[:, None], mx.arange(n)[None, :]
    colliding = mx.all(depth > 0, axis=-1) & (i != j)[None, :, :] & active[:, :, None] & active[:, None, :]
    axis = mx.argmin(depth, axis=-1)
    # Opposite tie-breaking directions prevent coincident centers from sticking.
    sign = mx.where(delta != 0, mx.sign(delta), mx.where(i < j, -1.0, 1.0)[None, :, :, None])
    force = mx.sum(sign * depth * (mx.arange(3) == axis[..., None]) * colliding[..., None], axis=2)
    if containers is not None:
        force = force + (mx.maximum(-p, 0.0) - mx.maximum(p+d-containers[:, None, :], 0.0)) * active[..., None]
    return force / mx.maximum(1.0, mx.sqrt(mx.sum(force*force, axis=-1, keepdims=True)))


@lru_cache(maxsize=8)
def _transition(mode, penalty_mode="volume", clip_bounds=True, boundary_strength=0.0):
    def step(p, d, profits, containers, active, energy, noise, toggle, uniform, temperature, penalty, strength, insertion_uniform=None):
        proposed = p + strength * _forces(p, d, active, None if clip_bounds else containers) + noise
        if clip_bounds:
            proposed = mx.minimum(mx.maximum(proposed, 0.0), mx.maximum(containers[:, None, :] - d, 0.0))
        selected = active ^ toggle
        proposed = mx.where((active & selected)[..., None], proposed, p)
        fresh = mx.maximum(containers[:, None, :] - d, 0.0) * (
            insertion_uniform if insertion_uniform is not None else 0.5)
        proposed = mx.where((~active & selected)[..., None], fresh, proposed)
        if mode == 'box':
            delta = (_local_energy(proposed, d, profits, selected, p, active, containers, penalty)
                     - _local_energy(p, d, profits, active, p, active, containers, penalty))
            if penalty_mode == "profit":
                delta = _profit_box_delta(p, proposed, d, profits, active, selected, containers)
            delta = delta + boundary_strength * (
                _boundary_distance(proposed, d, containers) * selected
                - _boundary_distance(p, d, containers) * active)
            accept = (delta <= 0) | (uniform < mx.exp(-delta / mx.maximum(temperature, 1e-12)))
            p = mx.where(accept[..., None], proposed, p)
            active = mx.where(accept, selected, active)
            rate = mx.mean(accept.astype(mx.float32), axis=1)
        else:
            delta = _penalized_energy(proposed, d, profits, selected, containers, penalty, penalty_mode, boundary_strength) - energy
            accept = (delta <= 0) | (uniform[:, 0] < mx.exp(-delta / mx.maximum(temperature, 1e-12)))
            p = mx.where(accept[:, None, None], proposed, p)
            active = mx.where(accept[:, None], selected, active)
            rate = accept.astype(mx.float32)
        # Local decisions are coupled: always recompute actual combined energy.
        energy = _penalized_energy(p, d, profits, active, containers, penalty, penalty_mode, boundary_strength)
        return p, active, energy, rate
    return mx.compile(step)


def anneal_force_population(positions, dimensions, profits, containers, active,
        transitions, temperature, seed, overlap_penalty, mode='box', strength=3.0, penalty_mode="volume", clip_bounds=True, boundary_strength=0.0, rotation_probability=0.0, return_dimensions=False, return_feasible=False):
    p, d, profits, containers = [mx.array(x, dtype=mx.float32) for x in
                                (positions, dimensions, profits, containers)]
    active = mx.array(active, dtype=mx.bool_)
    if clip_bounds:
        p = mx.where(active[..., None], mx.minimum(mx.maximum(p, 0), mx.maximum(containers[:, None, :] - d, 0)), p)
    energy = _penalized_energy(p, d, profits, active, containers, overlap_penalty, penalty_mode, boundary_strength)
    best_p, best_active, best_energy = p, active, energy
    accepted = mx.zeros((p.shape[0],))
    keys = mx.random.split(mx.random.key(seed), 3)
    shape = (transitions, p.shape[0], p.shape[1])
    noise = 3.0 * mx.random.normal(shape=(*shape, 3), key=keys[0])
    toggle = mx.random.uniform(shape=shape, key=keys[1]) < .08
    uniform = mx.random.uniform(shape=shape, key=keys[2])
    insertion_uniforms = mx.random.uniform(shape=(*shape, 3), key=mx.random.key(seed ^ 18773))
    step = _transition(mode, penalty_mode, clip_bounds, boundary_strength)
    best_dimensions = d
    if rotation_probability:
        from mlx_sa_rotation import rotation_step, rotation_randoms
        rotations, rotation_choices, rotation_uniforms = rotation_randoms(
            seed, transitions, p.shape[0], p.shape[1], rotation_probability, False)
        rotate = rotation_step(mode, penalty_mode, clip_bounds, boundary_strength)
    archive = None
    if return_feasible:
        from mlx_feasible_archive import FeasibleArchive
        archive = FeasibleArchive(p, d, active)
        archive.update(p, d, active, profits, containers)
    for t in range(transitions):
        p, active, energy, rate = step(p, d, profits, containers, active, energy,
            noise[t], toggle[t], uniform[t], temperature, overlap_penalty, strength, insertion_uniforms[t])
        if archive is not None:
            archive.update(p, d, active, profits, containers)
        interim = energy < best_energy
        best_p = mx.where(interim[:, None, None], p, best_p)
        best_active = mx.where(interim[:, None], active, best_active)
        best_dimensions = mx.where(interim[:, None, None], d, best_dimensions)
        best_energy = mx.minimum(best_energy, energy)
        if rotation_probability:
            p, d, energy = rotate(p, d, profits, containers, active, energy,
                rotations[t], rotation_choices[t], rotation_uniforms[t], temperature, overlap_penalty)
        if archive is not None:
            archive.update(p, d, active, profits, containers)
        improved = energy < best_energy
        best_p = mx.where(improved[:, None, None], p, best_p)
        best_active = mx.where(improved[:, None], active, best_active)
        best_dimensions = mx.where(improved[:, None, None], d, best_dimensions)
        best_energy = mx.minimum(best_energy, energy)
        accepted = accepted + rate
    rate = accepted / max(1, transitions)
    mx.eval(p, active, best_p, best_active, energy, best_energy, rate)
    result = tuple(x.tolist() for x in (p, active, best_p, best_active, energy, best_energy, rate))

    if return_dimensions:
        result = (*result, d.tolist(), best_dimensions.tolist())
    if return_feasible:
        result = (*result, archive.export())
    return result
