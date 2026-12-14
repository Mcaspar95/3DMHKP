"""Batched MLX kernel for experimental absolute-coordinate box relaxation."""

from __future__ import annotations

from functools import lru_cache

import math

import mlx.core as mx


@lru_cache(maxsize=1)
def _compiled_force_step():
    """Compile one reusable force step; inputs retain a population batch axis."""

    def relax(positions, dimensions, profits, containers, active, attraction, step):
        upper = mx.maximum(containers[:, None, :] - dimensions, 0.0)
        positions = mx.minimum(mx.maximum(positions, 0.0), upper)
        count = positions.shape[1]
        eye = mx.eye(count, dtype=mx.bool_)[None, :, :]
        axes = mx.arange(3)[None, None, None, :]
        profit_i = profits[:, :, None]
        profit_j = profits[:, None, :]
        total_profit = mx.maximum(profit_i + profit_j, 1e-12)
        active_pair = active[:, :, None] & active[:, None, :]

        lower_i = positions[:, :, None, :]
        lower_j = positions[:, None, :, :]
        upper_i = lower_i + dimensions[:, :, None, :]
        upper_j = lower_j + dimensions[:, None, :, :]
        overlap = mx.minimum(upper_i, upper_j) - mx.maximum(lower_i, lower_j)
        colliding = mx.all(overlap > 0.0, axis=-1) & ~eye & active_pair
        least_axis = mx.argmin(overlap, axis=-1)
        axis_mask = axes == least_axis[..., None]
        penetration = mx.take_along_axis(overlap, least_axis[..., None], axis=-1)
        center_i = lower_i + dimensions[:, :, None, :] / 2.0
        center_j = lower_j + dimensions[:, None, :, :] / 2.0
        direction = mx.where(center_i <= center_j, -1.0, 1.0)
        share = profit_j / total_profit
        pair_force = mx.where(
            colliding[..., None] & axis_mask,
            direction * (penetration + 1e-3) * share[..., None], 0.0)
        force = (mx.sum(pair_force, axis=2) - attraction * positions) * active[..., None]
        return mx.minimum(mx.maximum(positions + step * force, 0.0), upper)

    return mx.compile(relax)


def relax_batch(positions, dimensions, profits, containers, active, iterations: int,
                attraction: float = 0.01):
    """Relax batches represented by nested Python sequences on the Metal GPU."""
    if iterations <= 0:
        return positions
    result = mx.array(positions, dtype=mx.float32)
    dimensions = mx.array(dimensions, dtype=mx.float32)
    profits = mx.array(profits, dtype=mx.float32)
    containers = mx.array(containers, dtype=mx.float32)
    active = mx.array(active, dtype=mx.bool_)
    upper = mx.maximum(containers[:, None, :] - dimensions, 0.0)
    result = mx.minimum(mx.maximum(result, 0.0), upper)
    attraction = mx.array(attraction, dtype=mx.float32)
    force_step = _compiled_force_step()
    for iteration in range(iterations):
        step = mx.array(0.55 / (1.0 + 0.01 * iteration), dtype=mx.float32)
        result = force_step(result, dimensions, profits, containers, active,
                            attraction, step)
    mx.eval(result)
    return result.tolist()


def _boundary_distance(positions, dimensions, containers):
    """Squared lower/upper wall excursion, per box (coordinate units squared)."""
    lower = mx.maximum(-positions, 0.0)
    upper = mx.maximum(positions + dimensions - containers[:, None, :], 0.0)
    return mx.sum(lower * lower + upper * upper, axis=-1)


def _penalized_energy(positions, dimensions, profits, active, containers,
                      overlap_penalty, penalty_mode="volume", boundary_strength=0.0):
    lower_i = positions[:, :, None, :]
    lower_j = positions[:, None, :, :]
    overlap = (mx.minimum(lower_i + dimensions[:, :, None, :],
                          lower_j + dimensions[:, None, :, :])
               - mx.maximum(lower_i, lower_j))
    overlap_volume = mx.prod(mx.maximum(overlap, 0.0), axis=-1)
    count = positions.shape[1]
    pairs = mx.arange(count)[:, None] < mx.arange(count)[None, :]
    active_pairs = active[:, :, None] & active[:, None, :] & pairs[None, :, :]
    collision_cost = mx.sum(overlap_volume * active_pairs, axis=(1, 2))
    profit = mx.sum(profits * active, axis=1)
    distance_cost = boundary_strength * mx.sum(_boundary_distance(positions, dimensions, containers) * active, axis=1)
    inside = mx.prod(mx.maximum(0.0,
        mx.minimum(positions + dimensions, containers[:, None, :])
        - mx.maximum(positions, 0.0)), axis=-1)
    outside = mx.maximum(0.0, mx.prod(dimensions, axis=-1) - inside)
    if penalty_mode == "profit":
        touching = (overlap_volume > 0) & active[:, :, None] & active[:, None, :]
        touching = touching & (mx.arange(count)[:, None] != mx.arange(count)[None, :])[None, :, :]
        protruding = mx.any((positions < 0) | (positions + dimensions > containers[:, None, :]), axis=-1)
        invalid = mx.any(touching, axis=-1) | protruding
        return mx.sum(profits * active * invalid, axis=1) - profit + distance_cost
    boundary_cost = mx.sum(outside * active, axis=1)
    return overlap_penalty * (collision_cost + boundary_cost) - profit + distance_cost


def _overlap_directed_displacement(positions, dimensions, active, containers,
                                   box_index, fallback, clip_bounds):
    """O(batch * boxes) neighbor checks for one selected box per individual.

    Choose the shortest separating translation among intersecting neighbors,
    axes and signs. Reject destinations outside bounds when clipping is enabled.
    Other collisions are deliberately left for the total-energy acceptance test.
    """
    chosen = mx.arange(positions.shape[1])[None, :] == box_index[:, None]
    p = mx.sum(mx.where(chosen[..., None], positions, 0), axis=1)
    d = mx.sum(mx.where(chosen[..., None], dimensions, 0), axis=1)
    selected_active = mx.any(chosen & active, axis=1)
    intersects = mx.all((p[:, None, :] < positions + dimensions)
                       & (positions < (p + d)[:, None, :]), axis=-1)
    intersects = intersects & active & ~chosen & selected_active[:, None]
    # A small clearance avoids float32 rounding leaving a positive intersection.
    epsilon = 1e-5 * mx.maximum(1.0, mx.max(containers, axis=-1))
    negative = positions - (p + d)[:, None, :] - epsilon[:, None, None]
    positive = positions + dimensions - p[:, None, :] + epsilon[:, None, None]
    moves = mx.stack((negative, positive), axis=-1)  # batch, neighbor, axis, sign
    valid = mx.broadcast_to(intersects[..., None, None], moves.shape)
    if clip_bounds:
        destination = p[:, None, :, None] + moves
        valid = valid & (destination >= 0) & (destination + d[:, None, :, None]
                                              <= containers[:, None, :, None])
    scores = mx.where(valid, mx.abs(moves), float("inf")).reshape(positions.shape[0], -1)
    index = mx.argmin(scores, axis=1)
    found = mx.any(valid, axis=(1, 2, 3))
    distance = mx.take_along_axis(moves.reshape(positions.shape[0], -1), index[:, None], axis=1)
    axis = (index // 2) % 3
    directed = distance * (mx.arange(3)[None, :] == axis[:, None])
    return mx.where(found[:, None], directed, fallback), found


def _selected_box(positions, dimensions, active, box_index):
    """Gather one box per packing without host synchronization."""
    chosen = mx.arange(positions.shape[1])[None, :] == box_index[:, None]
    p = mx.sum(mx.where(chosen[..., None], positions, 0), axis=1)
    d = mx.sum(mx.where(chosen[..., None], dimensions, 0), axis=1)
    selected_active = mx.any(chosen & active, axis=1)
    return chosen, p, d, selected_active


def _snap_displacement(positions, dimensions, active, containers, box_index,
                       axis, neighbor_index, positive, clip_bounds):
    """Snap a selected box to a wall or one face of a selected neighbor."""
    chosen, p, d, selected_active = _selected_box(
        positions, dimensions, active, box_index)
    neighbor = mx.arange(positions.shape[1])[None, :] == neighbor_index[:, None]
    q = mx.sum(mx.where(neighbor[..., None], positions, 0), axis=1)
    qd = mx.sum(mx.where(neighbor[..., None], dimensions, 0), axis=1)
    neighbor_active = mx.any(neighbor & active, axis=1) & (neighbor_index != box_index)
    wall = mx.where(positive[:, None], containers - d, 0.0)
    face = mx.where(positive[:, None], q + qd, q - d)
    target = mx.where(neighbor_active[:, None], face, wall)
    if clip_bounds:
        target = mx.minimum(mx.maximum(target, 0.0), mx.maximum(containers - d, 0.0))
    selected_axis = mx.arange(3)[None, :] == axis[:, None]
    displacement = mx.where(selected_axis, target - p, 0.0)
    valid = selected_active & mx.any(mx.abs(displacement) > 1e-7, axis=1)
    return displacement, valid


def _compaction_displacement(positions, dimensions, active, box_index, axis):
    """Maximally slide one box toward the lower wall along one axis."""
    chosen, p, d, selected_active = _selected_box(
        positions, dimensions, active, box_index)
    axes = mx.arange(3)
    other_axes = axes[None, None, :] != axis[:, None, None]
    projected_overlap = mx.all((~other_axes) |
        ((p[:, None, :] < positions + dimensions) &
         (positions < (p + d)[:, None, :])), axis=-1)
    below = positions + dimensions <= p[:, None, :]
    support = mx.sum(mx.where(below, positions + dimensions, 0.0) *
                     (axes[None, None, :] == axis[:, None, None]), axis=-1)
    blockers = projected_overlap & active & ~chosen
    target = mx.max(mx.where(blockers, support, 0.0), axis=1)
    current = mx.sum(p * (axes[None, :] == axis[:, None]), axis=1)
    distance = mx.minimum(target - current, 0.0)
    displacement = distance[:, None] * (axes[None, :] == axis[:, None])
    valid = selected_active & (distance < -1e-7)
    return displacement, valid


@lru_cache(maxsize=8)
def _compiled_displacement_transition(penalty_mode="volume", clip_bounds=True,
                                      boundary_strength=0.0):
    """Accept a precomputed single-box displacement as one SA proposal."""
    def transition(positions, dimensions, profits, containers, active, energy,
                   box_index, displacement, valid, uniform, temperature,
                   overlap_penalty):
        chosen = mx.arange(positions.shape[1])[None, :] == box_index[:, None]
        proposed = positions + chosen[..., None] * displacement[:, None, :]
        if clip_bounds:
            proposed = mx.minimum(mx.maximum(proposed, 0.0),
                                  mx.maximum(containers[:, None, :] - dimensions, 0.0))
        proposed_energy = _penalized_energy(
            proposed, dimensions, profits, active, containers, overlap_penalty,
            penalty_mode, boundary_strength)
        delta = proposed_energy - energy
        accept = valid & ((delta <= 0.0) |
            (uniform < mx.exp(-delta / mx.maximum(temperature, 1e-12))))
        positions = mx.where(accept[:, None, None], proposed, positions)
        energy = mx.where(accept, proposed_energy, energy)
        return positions, active, energy, accept
    return mx.compile(transition)


def _swap_indices(active, first_scores, second_scores, exchange):
    """Choose an eligible pair per packing for one of the two swap types."""
    first = mx.argmax(mx.where(active, first_scores, -1.0), axis=1)
    first_mask = mx.arange(active.shape[1])[None, :] == first[:, None]
    if exchange:
        second_eligible = ~active
        valid = mx.any(active, axis=1) & mx.any(second_eligible, axis=1)
    else:
        second_eligible = active & ~first_mask
        valid = mx.sum(active.astype(mx.int32), axis=1) >= 2
    second = mx.argmax(mx.where(second_eligible, second_scores, -1.0), axis=1)
    return first, second, valid


@lru_cache(maxsize=16)
def _compiled_swap_transition(penalty_mode="volume", clip_bounds=True,
                              boundary_strength=0.0, exchange=False):
    """Exchange two insiders' anchors or exchange an insider with an outsider.

    ``exchange=False`` is a geometric position swap.  ``exchange=True``
    atomically replaces the packed box with the excluded box at its anchor,
    avoiding a delete-then-insert energy barrier.
    """
    def transition(positions, dimensions, profits, containers, active, energy,
                   first, second, uniform, temperature, overlap_penalty):
        indices = mx.arange(positions.shape[1])[None, :]
        first_mask, second_mask = indices == first[:, None], indices == second[:, None]
        first_p = mx.sum(mx.where(first_mask[..., None], positions, 0), axis=1)
        second_p = mx.sum(mx.where(second_mask[..., None], positions, 0), axis=1)
        proposed = mx.where(first_mask[..., None], second_p[:, None, :], positions)
        proposed = mx.where(second_mask[..., None], first_p[:, None, :], proposed)
        first_active = mx.any(first_mask & active, axis=1)
        second_active = mx.any(second_mask & active, axis=1)
        proposed_active = active
        if exchange:
            proposed_active = mx.where(first_mask, second_active[:, None], proposed_active)
            proposed_active = mx.where(second_mask, first_active[:, None], proposed_active)
            eligible = first_active & ~second_active
        else:
            eligible = first_active & second_active
        valid = (first != second) & eligible
        if clip_bounds:
            box_fits = mx.all((proposed >= 0) &
                              (proposed + dimensions <= containers[:, None, :]), axis=-1)
            fits = mx.all(~proposed_active | box_fits, axis=1)
            valid = valid & fits
        proposed_energy = _penalized_energy(
            proposed, dimensions, profits, proposed_active, containers, overlap_penalty,
            penalty_mode, boundary_strength)
        delta = proposed_energy - energy
        accept = valid & ((delta <= 0.0) |
            (uniform < mx.exp(-delta / mx.maximum(temperature, 1e-12))))
        positions = mx.where(accept[:, None, None], proposed, positions)
        active = mx.where(accept[:, None], proposed_active, active)
        energy = mx.where(accept, proposed_energy, energy)
        return positions, active, energy, accept
    return mx.compile(transition)


@lru_cache(maxsize=8)
def _compiled_anneal_transition(penalty_mode="volume", clip_bounds=True, boundary_strength=0.0, overlap_directed=False):
    def transition(positions, dimensions, profits, containers, active, energy,
                   box_index, displacement, toggle, uniform, temperature,
                   overlap_penalty, insertion_uniform=None):
        count = positions.shape[1]
        if overlap_directed:
            displacement, found = _overlap_directed_displacement(
                positions, dimensions, active, containers, box_index, displacement, clip_bounds)
            toggle = toggle & ~found
        chosen = mx.arange(count)[None, :] == box_index[:, None]
        proposed_positions = positions + chosen[..., None] * displacement[:, None, :]
        upper = mx.maximum(containers[:, None, :] - dimensions, 0.0)
        if clip_bounds:
            proposed_positions = mx.minimum(mx.maximum(proposed_positions, 0.0), upper)
        proposed_active = mx.where(chosen & toggle[:, None], ~active, active)
        # Inactive coordinates are inert; activation starts at a fresh in-bounds point.
        proposed_positions = mx.where((active & proposed_active)[..., None], proposed_positions, positions)
        fresh = upper * (insertion_uniform[:, None, :] if insertion_uniform is not None else 0.5)
        proposed_positions = mx.where((~active & proposed_active)[..., None], fresh, proposed_positions)
        proposed_energy = _penalized_energy(
            proposed_positions, dimensions, profits, proposed_active,
            containers, overlap_penalty, penalty_mode, boundary_strength)
        delta = proposed_energy - energy
        accept = (delta <= 0.0) | (
            uniform < mx.exp(-delta / mx.maximum(temperature, 1e-12)))
        positions = mx.where(accept[:, None, None], proposed_positions, positions)
        active = mx.where(accept[:, None], proposed_active, active)
        energy = mx.where(accept, proposed_energy, energy)
        return positions, active, energy, accept

    return mx.compile(transition)


def anneal_population(positions, dimensions, profits, containers, active,
                      transitions: int, temperature: float, seed: int,
                      overlap_penalty: float = 10.0,
                      compaction_bias: float = 0.0,
                      penalty_mode: str = "volume", clip_bounds: bool = True, boundary_strength: float = 0.0, rotation_probability=0.0, return_dimensions=False, dispatch="staged", return_feasible=False, overlap_directed_probability=0.0, single_axis_probability=0.0, snap_probability=0.0, swap_probability=0.0, selection_swap_probability=0.0, compaction_probability=0.0, large_move_probability=0.0, large_move_scale=3.0):
    """Run a complete coordinate/selection SA block without host synchronization."""
    if not math.isfinite(single_axis_probability) or not 0 <= single_axis_probability <= 1:
        raise ValueError("single_axis_probability must be between 0 and 1")
    if not math.isfinite(overlap_directed_probability) or not 0 <= overlap_directed_probability <= 1:
        raise ValueError("overlap_directed_probability must be between 0 and 1")
    if not math.isfinite(compaction_bias) or compaction_bias < 0:
        raise ValueError("compaction_bias must be finite and non-negative")
    probabilities = (snap_probability, swap_probability, selection_swap_probability,
                     compaction_probability, large_move_probability)
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
        raise ValueError("MLX move probabilities must be between 0 and 1")
    if (snap_probability + swap_probability + selection_swap_probability +
            compaction_probability > 1):
        raise ValueError("snap, position-swap, selection-swap, and compaction probabilities must sum to at most 1")
    if not math.isfinite(large_move_scale) or large_move_scale <= 0:
        raise ValueError("large_move_scale must be finite and positive")
    if dispatch not in ("staged", "homogeneous"):
        raise ValueError("dispatch must be staged or homogeneous")
    positions = mx.array(positions, dtype=mx.float32)
    dimensions = mx.array(dimensions, dtype=mx.float32)
    profits = mx.array(profits, dtype=mx.float32)
    containers = mx.array(containers, dtype=mx.float32)
    active = mx.array(active, dtype=mx.bool_)
    upper = mx.maximum(containers[:, None, :] - dimensions, 0.0)
    if clip_bounds:
        positions = mx.where(active[..., None], mx.minimum(mx.maximum(positions, 0.0), upper), positions)
    population, count = positions.shape[:2]
    key = mx.random.key(seed)
    key_box, key_move, key_toggle, key_accept = mx.random.split(key, 4)
    box_indices = mx.random.randint(
        0, count, shape=(transitions, population), key=key_box)
    displacement = mx.random.normal(
        shape=(transitions, population, 3), key=key_move) * 3.0
    if large_move_probability:
        scale_keys = mx.random.split(mx.random.key(seed ^ 45233), 2)
        large = mx.random.uniform(shape=(transitions, population), key=scale_keys[0]) < large_move_probability
        displacement = displacement * mx.where(large[..., None], large_move_scale, 1.0)
    if single_axis_probability:
        axis_key, select_key = mx.random.split(mx.random.key(seed ^ 57281), 2)
        single_axes = mx.random.randint(0, 3, shape=(transitions, population), key=axis_key)
        single_moves = mx.random.uniform(shape=(transitions, population), key=select_key) < single_axis_probability
        displacement = displacement * (~single_moves[..., None] |
                                       (mx.arange(3) == single_axes[..., None]))
    # Independent keys preserve baseline noise/toggles for paired seed trials.
    # Half of translations receive a one-axis drift toward the lower wall.
    # Keep the original noise and occasional outward moves to escape jams.
    if compaction_bias:
        bias_key = mx.random.key(seed ^ 917)
        axis_key, mask_key = mx.random.split(bias_key, 2)
        axes = mx.random.randint(0, 3, shape=(transitions, population), key=axis_key)
        if single_axis_probability:
            axes = mx.where(single_moves, single_axes, axes)
        biased = mx.random.uniform(shape=(transitions, population), key=mask_key) < 0.5
        displacement = displacement - compaction_bias * biased[..., None] * (
            mx.arange(3) == axes[..., None])
    toggles = mx.random.uniform(
        shape=(transitions, population), key=key_toggle) < 0.08
    uniforms = mx.random.uniform(
        shape=(transitions, population), key=key_accept)
    insertion_uniforms = mx.random.uniform(shape=(transitions, population, 3),
        key=mx.random.key(seed ^ 18773))
    operator_keys = mx.random.split(mx.random.key(seed ^ 60493), 6)
    operator_uniforms = mx.random.uniform(shape=(transitions,), key=operator_keys[0]).tolist()
    axes = mx.random.randint(0, 3, shape=(transitions, population), key=operator_keys[1])
    neighbors = mx.random.randint(0, count, shape=(transitions, population), key=operator_keys[2])
    sides = mx.random.uniform(shape=(transitions, population), key=operator_keys[3]) < .5
    first_swap_scores = mx.random.uniform(
        shape=(transitions, population, count), key=operator_keys[4])
    second_swap_scores = mx.random.uniform(
        shape=(transitions, population, count), key=operator_keys[5])
    temperature = mx.array(temperature, dtype=mx.float32)
    overlap_penalty = mx.array(overlap_penalty, dtype=mx.float32)
    energy = _penalized_energy(
        positions, dimensions, profits, active, containers, overlap_penalty, penalty_mode, boundary_strength)
    best_positions, best_active, best_energy = positions, active, energy
    accepted = mx.zeros((population,), dtype=mx.float32)
    transition = _compiled_anneal_transition(penalty_mode, clip_bounds, boundary_strength)
    displacement_transition = _compiled_displacement_transition(
        penalty_mode, clip_bounds, boundary_strength)
    swap_transition = _compiled_swap_transition(
        penalty_mode, clip_bounds, boundary_strength, False)
    selection_swap_transition = _compiled_swap_transition(
        penalty_mode, clip_bounds, boundary_strength, True)
    best_dimensions = dimensions
    if rotation_probability:
        from mlx_sa_rotation import rotation_step, rotation_randoms
        rotations, rotation_choices, rotation_uniforms = rotation_randoms(
            seed, transitions, positions.shape[0], positions.shape[1], rotation_probability, True)
        rotate = rotation_step("packing", penalty_mode, clip_bounds, boundary_strength)
    archive = None
    if return_feasible:
        from mlx_feasible_archive import FeasibleArchive
        archive = FeasibleArchive(positions, dimensions, active)
        archive.update(positions, dimensions, active, profits, containers)
    import random
    schedule_rng = random.Random(seed ^ 29173)
    directed_rng = random.Random(seed ^ 71839)
    directed_transition = (_compiled_anneal_transition(penalty_mode, clip_bounds, boundary_strength, True)
                           if overlap_directed_probability else None)
    rotation_fraction = rotation_probability / (1.0 + rotation_probability)
    movement_steps = 0
    for step in range(transitions):
        rotation_only = dispatch == "homogeneous" and schedule_rng.random() < rotation_fraction
        if not rotation_only:
            operator = operator_uniforms[step]
            if operator < snap_probability:
                move, valid = _snap_displacement(
                    positions, dimensions, active, containers, box_indices[step],
                    axes[step], neighbors[step], sides[step], clip_bounds)
                positions, active, energy, accept = displacement_transition(
                    positions, dimensions, profits, containers, active, energy,
                    box_indices[step], move, valid, uniforms[step], temperature,
                    overlap_penalty)
            elif operator < snap_probability + swap_probability:
                first, second, valid = _swap_indices(
                    active, first_swap_scores[step], second_swap_scores[step], False)
                positions, active, energy, accept = swap_transition(
                    positions, dimensions, profits, containers, active, energy,
                    first, second, uniforms[step],
                    temperature, overlap_penalty)
                accept = accept & valid
            elif operator < snap_probability + swap_probability + selection_swap_probability:
                first, second, valid = _swap_indices(
                    active, first_swap_scores[step], second_swap_scores[step], True)
                positions, active, energy, accept = selection_swap_transition(
                    positions, dimensions, profits, containers, active, energy,
                    first, second, uniforms[step], temperature, overlap_penalty)
                accept = accept & valid
            elif operator < (snap_probability + swap_probability +
                             selection_swap_probability + compaction_probability):
                move, valid = _compaction_displacement(
                    positions, dimensions, active, box_indices[step], axes[step])
                positions, active, energy, accept = displacement_transition(
                    positions, dimensions, profits, containers, active, energy,
                    box_indices[step], move, valid, uniforms[step], temperature,
                    overlap_penalty)
            else:
                move = (directed_transition if overlap_directed_probability
                        and directed_rng.random() < overlap_directed_probability else transition)
                positions, active, energy, accept = move(
                    positions, dimensions, profits, containers, active, energy,
                    box_indices[step], displacement[step], toggles[step], uniforms[step],
                    temperature, overlap_penalty, insertion_uniforms[step])
            accepted = accepted + accept
            movement_steps += 1
            interim = energy < best_energy
            best_positions = mx.where(interim[:, None, None], positions, best_positions)
            best_active = mx.where(interim[:, None], active, best_active)
            best_dimensions = mx.where(interim[:, None, None], dimensions, best_dimensions)
            best_energy = mx.minimum(best_energy, energy)
            if archive is not None:
                archive.update(positions, dimensions, active, profits, containers)
        if rotation_probability and (dispatch == "staged" or rotation_only):
            selected = rotations[step]
            if rotation_only:
                selected = mx.arange(count)[None, :] == box_indices[step, :, None]
            positions, dimensions, energy = rotate(positions, dimensions, profits, containers, active, energy,
                selected, rotation_choices[step], rotation_uniforms[step], temperature, overlap_penalty)
            if archive is not None:
                archive.update(positions, dimensions, active, profits, containers)
        improved = energy < best_energy
        best_positions = mx.where(improved[:, None, None], positions, best_positions)
        best_active = mx.where(improved[:, None], active, best_active)
        best_dimensions = mx.where(improved[:, None, None], dimensions, best_dimensions)
        best_energy = mx.minimum(energy, best_energy)
    acceptance_rate = accepted / max(1, movement_steps)
    mx.eval(positions, active, best_positions, best_active, energy, best_energy,
            acceptance_rate)
    result = (positions.tolist(), active.tolist(), best_positions.tolist(),
            best_active.tolist(), energy.tolist(), best_energy.tolist(),
            acceptance_rate.tolist())

    if return_dimensions:
        result = (*result, dimensions.tolist(), best_dimensions.tolist())
    if return_feasible:
        result = (*result, archive.export())
    return result
