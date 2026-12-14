"""Scalable metaheuristics for the profitable VRP with 3-D packing.

The algorithms use the same instance dictionary as ``3dkp_cvrp.py``.  A
candidate consists of a vehicle assignment (0 means not served) and a visit
priority for every customer.  A deterministic extreme-point decoder turns it
into feasible routes and non-overlapping orthogonal packings.
"""

from __future__ import annotations

from rotation_policy import rotation_policy
from native_heuristics import BACKEND as _FAST_GEOMETRY
import math
import os
import random
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import permutations
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from native_decoder import BACKEND as _NATIVE_BACKEND
except ImportError:
    _NATIVE_BACKEND = None

Point = Tuple[int, int, int]
Dims = Tuple[int, int, int]
ProgressCallback = Optional[Callable[["Solution"], None]]
TemperatureControl = Optional[Callable[[], Optional[float]]]
StopCallback = Optional[Callable[[], bool]]


def _orientations(dims: Sequence[int], allow_rotations: bool = True) -> Tuple[Dims, ...]:
    return tuple(dict.fromkeys(permutations(tuple(dims), 3))) if allow_rotations else (tuple(dims),)


@dataclass(frozen=True)
class Placement:
    customer: int
    position: Point
    dims: Dims


@dataclass
class Solution:
    objective: float
    revenue: float
    travel_cost: float
    routes: Dict[int, List[int]]
    packing: Dict[int, List[Placement]]
    served: List[int]
    assignment: Tuple[int, ...]
    order: Tuple[int, ...]
    search_steps: int = 0
    temperature: Optional[float] = None
    population_unique: Optional[int] = None
    population_served_range: Optional[Tuple[int, int]] = None
    population_average_objective: Optional[float] = None
    absolute_backend: Optional[str] = None
    acceptance_rate: Optional[float] = None
    penalized_energy: Optional[float] = None
    mutation_rate: Optional[float] = None
    heuristic_mutation_rate: Optional[float] = None
    # Optional checkpoint members, populated only when capture_population=True.
    population_members: Tuple["Solution", ...] = ()
    population_label: Optional[str] = None
    is_feasible: Optional[bool] = None
    constraint_violation: Optional[float] = None
    overlap_violation: Optional[float] = None
    overlap_box_count: Optional[int] = None
    recovery_source_overlap: Optional[Tuple[int, int, float]] = None
    boundary_violation: Optional[float] = None
    capacity_violation: Optional[float] = None
    population_feasible_count: Optional[int] = None
    population_size: Optional[int] = None
    initial_feasible_revenue: Optional[float] = None
    best_feasible_solution: Optional["Solution"] = None
    best_penalized_solution: Optional["Solution"] = None
    sa_dispatch: Optional[str] = None
    archive_recovered: bool = False
    solver_status: Optional[str] = None
    objective_upper_bound: Optional[float] = None
    relative_gap: Optional[float] = None
    benders_cuts: Optional[int] = None
    elapsed_seconds: Optional[float] = None

    def packing_as_dicts(self) -> Dict[int, List[dict]]:
        """Return the format consumed by the plotting functions in the model."""
        return {
            k: [{"i": p.customer, "pos": p.position, "dims": p.dims}
                for p in placements]
            for k, placements in self.packing.items()
        }


@dataclass(frozen=True)
class Candidate:
    # Entries correspond to sorted customer ids.  0 means unserved.
    assignment: Tuple[int, ...]
    # A permutation of indices into assignment.
    order: Tuple[int, ...]
    # One (A, B, C, orientations) sequence-triple genome per vehicle.
    # Empty retains compatibility with callers that want the legacy decoder.
    packing_genome: Tuple[tuple, ...] = ()
    # Optional persistent absolute coordinates, one n-position tuple per vehicle.
    absolute_positions: Tuple[tuple, ...] = ()


class Decoder:
    """Decode candidates; optionally retain and penalize infeasible SA layouts."""

    def __init__(self, instance: dict, cache_size: int = 50_000,
                 absolute_relaxation_steps: int = 0,
                 absolute_backend: str = "auto", penalize_overlaps: bool = False,
                 penalty_mode: str = "volume", clip_bounds: bool = True, boundary_strength: float = 0.0, overlap_penalty_multiplier: float = 1.0, allow_rotations=None):
        instance = rotation_policy(instance, allow_rotations)
        if not math.isfinite(overlap_penalty_multiplier) or overlap_penalty_multiplier <= 0:
            raise ValueError("overlap_penalty_multiplier must be finite and positive")
        if penalty_mode == "profit" and overlap_penalty_multiplier != 1:
            raise ValueError("The overlap penalty multiplier applies to volume mode; use 1 for profit mode")
        self.overlap_penalty_multiplier = overlap_penalty_multiplier
        self.instance = instance
        self.penalize_overlaps = penalize_overlaps
        self.penalty_mode = penalty_mode
        self.clip_bounds = clip_bounds
        self.boundary_strength = boundary_strength if not clip_bounds else 0.0
        self.overlap_penalty = overlap_penalty_multiplier * 1.1 * max(
            (float(instance["revenues"][i]) / math.prod(d)
             for i, d in instance["items"].items()), default=0.0)
        self.customers = tuple(sorted(instance["items"]))
        self.m = int(instance["m"])
        self.orientation_choices = tuple(_orientations(instance["items"][i], instance.get("allow_rotations", True)) for i in self.customers)
        self.routing_enabled = float(instance.get("gamma", 1.0)) != 0.0
        self.cache_size = cache_size
        self.absolute_relaxation_steps = absolute_relaxation_steps
        self.absolute_backend = absolute_backend
        self._mlx_relax = None
        if absolute_backend not in ("auto", "mlx", "native"):
            raise ValueError("absolute_backend must be 'auto', 'mlx', or 'native'")
        if (absolute_relaxation_steps > 0 or
                (penalize_overlaps and absolute_backend == "mlx")) and absolute_backend != "native":
            try:
                from mlx_relaxation import relax_batch
                self._mlx_relax = relax_batch
            except ImportError:
                if absolute_backend == "mlx":
                    raise RuntimeError("absolute_backend='mlx' requires the mlx package")
        self._cache: Dict[Candidate, Solution] = {}
        # Cache by physical/economic item types rather than customer IDs so
        # interchangeable copies (common in benchmark data) share a solution.
        self._knapsack_cache: Dict[tuple, tuple] = {}
        self._native = _NATIVE_BACKEND
        self._prepared_triples = None
        if (self._native is not None and _FAST_GEOMETRY is not None
                and 0 < len(self.customers) <= 10000
                and _FAST_GEOMETRY.supported([], list(instance['items'].values()))
                and all(isinstance(v,int) for d in instance['items'].values() for v in d)):
            self._prepared_triples = _FAST_GEOMETRY.prepare_triples(self.orientation_choices)

    @staticmethod
    def _overlaps(pos: Point, dims: Dims, other: Placement) -> bool:
        return all(pos[a] < other.position[a] + other.dims[a]
                   and other.position[a] < pos[a] + dims[a] for a in range(3))

    def _pack(self, customer: int, container: Dims,
              placed: List[Placement], points: set[Point]) -> Optional[Placement]:
        best = None
        for dims in _orientations(self.instance["items"][customer], self.instance.get('allow_rotations', True)):
            for pos in points:
                if any(pos[a] + dims[a] > container[a] for a in range(3)):
                    continue
                p = Placement(customer, pos, dims)
                if any(self._overlaps(pos, dims, q) for q in placed):
                    continue
                # Prefer low, back-left placements and little bounding-box growth.
                ext = tuple(max((q.position[a] + q.dims[a] for q in placed), default=0)
                            for a in range(3))
                new_ext = tuple(max(ext[a], pos[a] + dims[a]) for a in range(3))
                score = (new_ext[0] * new_ext[1] * new_ext[2], pos[2], pos[1], pos[0], dims)
                if best is None or score < best[0]:
                    best = (score, p)
        return None if best is None else best[1]

    def _greedy_pack(self, order: Iterable[int], container: Dims) -> List[Placement]:
        """Pack a fixed priority order using the shared corner-placement heuristic."""
        weights = self.instance.get("weights", {})
        capacity = self.instance.get("weight_capacity")
        capacity = None if capacity is None else float(capacity)
        order = list(order)
        if self._native is not None:
            return [Placement(customer, position, dims)
                    for customer, position, dims in self._native.greedy(
                        order, self.instance["items"], weights, capacity, container,
                        allow_rotations=self.instance.get("allow_rotations", True)
                    )]
        placed: List[Placement] = []
        points = {(0, 0, 0)}
        load = 0.0
        for customer in order:
            item_weight = weights.get(customer, 0.0)
            if capacity is not None and load + item_weight > capacity + 1e-9:
                continue
            placement = self._pack(customer, container, placed, points)
            if placement is None:
                continue
            placed.append(placement)
            load += item_weight
            x, y, z = placement.position
            dx, dy, dz = placement.dims
            points.update(((x + dx, y, z), (x, y + dy, z), (x, y, z + dz)))
        return placed

    def _solve_knapsack(self, customers: Iterable[int], container: Dims,
                        deadline: Optional[float] = None) -> List[Placement]:
        """Select and pack a profitable subset under geometry and weight limits.

        Small pools use bounded branch-and-bound over selection, orientation,
        and position. Large pools use several deterministic greedy orders. The
        result depends on the pool, not on the master's route/visit order.
        """
        pool = tuple(sorted(customers))
        capacity = self.instance.get("weight_capacity")
        capacity = None if capacity is None else float(capacity)
        revenues = self.instance["revenues"]
        weights = self.instance.get("weights", {})

        def weight(customer: int) -> float:
            return float(weights.get(customer, 0.0))

        def descriptor(customer: int) -> tuple:
            return (tuple(self.instance["items"][customer]),
                    float(revenues[customer]), weight(customer))

        signature = tuple(sorted(descriptor(customer) for customer in pool))
        key = (container, signature, capacity)
        cached = self._knapsack_cache.get(key)
        if cached is not None:
            buckets: Dict[tuple, List[int]] = {}
            for customer in pool:
                buckets.setdefault(descriptor(customer), []).append(customer)
            return [Placement(buckets[item_type].pop(0), position, oriented)
                    for item_type, position, oriented in cached]

        def store(packing: List[Placement]) -> List[Placement]:
            if deadline is not None and time.monotonic() >= deadline:
                return packing  # A later call may spend more effort on this pool.
            self._knapsack_cache[key] = tuple(
                (descriptor(p.customer), p.position, p.dims) for p in packing
            )
            return packing

        def greedy(order: Iterable[int]) -> List[Placement]:
            return self._greedy_pack(order, container)

        # Large subset-selection problems need inexpensive evaluations. Trying
        # complementary profit/density orders is much less order-sensitive than
        # truncating the pool in the master's visit order.
        if len(pool) > 14:
            volume = lambda i: math.prod(self.instance["items"][i])
            orders = (
                sorted(pool, key=lambda i: (-revenues[i], i)),
                sorted(pool, key=lambda i: (-revenues[i] / volume(i), -revenues[i], i)),
                sorted(pool, key=lambda i: (-revenues[i] / max(weight(i), 1e-12),
                                             -revenues[i], i)),
                sorted(pool, key=lambda i: (-volume(i), -revenues[i], i)),
            )
            alternatives = [greedy(order) for order in orders]
            best = max(alternatives,
                       key=lambda packing: (sum(revenues[p.customer] for p in packing),
                                            len(packing)))
            return store(best)

        ordered = sorted(pool, key=lambda i: (-revenues[i],
                                               -math.prod(self.instance["items"][i]), i))
        suffix_profit = [0.0] * (len(ordered) + 1)
        for index in range(len(ordered) - 1, -1, -1):
            suffix_profit[index] = suffix_profit[index + 1] + max(0.0, revenues[ordered[index]])

        # A good incumbent makes the profit bound effective immediately. The
        # bounded search then spends effort only where it can beat this packing.
        initial_orders = (
            ordered,
            sorted(pool, key=lambda i: (-revenues[i] /
                                         math.prod(self.instance["items"][i]),
                                         -revenues[i], i)),
        )
        initial_packings = [greedy(order) for order in initial_orders]
        best = max(initial_packings,
                   key=lambda packing: (sum(revenues[p.customer] for p in packing),
                                        len(packing)))
        best_profit = sum(revenues[p.customer] for p in best)
        nodes = 0

        def search(index: int, placed: List[Placement], points: set[Point],
                   load: float, profit: float) -> None:
            nonlocal best, best_profit, nodes
            if profit > best_profit + 1e-9:
                best, best_profit = list(placed), profit
            if (index == len(ordered) or nodes >= 20_000
                    or (deadline is not None and time.monotonic() >= deadline)):
                return
            if profit + suffix_profit[index] <= best_profit + 1e-9:
                return
            nodes += 1
            customer = ordered[index]
            item_weight = weight(customer)
            if capacity is None or load + item_weight <= capacity + 1e-9:
                options = []
                for dims in _orientations(self.instance["items"][customer], self.instance.get('allow_rotations', True)):
                    for pos in points:
                        if any(pos[a] + dims[a] > container[a] for a in range(3)):
                            continue
                        if any(self._overlaps(pos, dims, other) for other in placed):
                            continue
                        extent = tuple(max([pos[a] + dims[a]] +
                                           [p.position[a] + p.dims[a] for p in placed])
                                       for a in range(3))
                        options.append(((math.prod(extent), pos[2], pos[1], pos[0]), pos, dims))
                for _score, pos, dims in sorted(options):
                    placement = Placement(customer, pos, dims)
                    x, y, z = pos
                    dx, dy, dz = dims
                    new_points = set(points)
                    new_points.update(((x + dx, y, z), (x, y + dy, z), (x, y, z + dz)))
                    new_placed = placed + [placement]
                    new_points = {p for p in new_points
                                  if all(p[a] <= container[a] for a in range(3))
                                  and not any(all(q.position[a] <= p[a] < q.position[a] + q.dims[a]
                                                  for a in range(3)) for q in new_placed)}
                    search(index + 1, new_placed, new_points,
                           load + item_weight, profit + revenues[customer])
            # Rejecting an item is a decision of this knapsack, not the master.
            search(index + 1, placed, points, load, profit)

        search(0, [], {(0, 0, 0)}, 0.0, 0.0)
        return store(best)

    def _sequence_triple_state(self, customers: Iterable[int], container: Dims,
                               genome: tuple):
        """Return order, oriented dimensions, and unrelaxed triple coordinates."""
        pool = set(customers)
        if not pool:
            return [], {}, {}
        sequences = genome[:3]
        orientations = genome[3]
        if self._prepared_triples is not None and self._native is not None:
            active = [i in pool for i in self.customers]
            evaluation_order = (lambda order: sorted(order, key=lambda i:
                (-self.instance['revenues'][self.customers[i]], i))) if self.absolute_relaxation_steps > 0 else None
            return self._prepared_triples.decode(genome, active, evaluation_order)
        ranks = [{item: rank for rank, item in enumerate(sequence)}
                 for sequence in sequences]
        ordered = [index for index in sequences[1]
                   if self.customers[index] in pool]
        dims_by_index = {}
        evaluation_order = (sorted(ordered, key=lambda index: (
            -self.instance["revenues"][self.customers[index]], index))
            if self.absolute_relaxation_steps > 0 else ordered)
        for index in evaluation_order:
            choices = self.orientation_choices[index]
            dims_by_index[index] = choices[orientations[index] % len(choices)]

        if self._native is not None and hasattr(self._native, "sequence_triple"):
            raw = self._native.sequence_triple(ordered, dims_by_index, ranks, container)
            positions = {index: position for index, position in raw}
        else:
            positions = {}
            placed = []
            for index in ordered:
                x = y = z = 0
                for other in placed:
                    a_before = ranks[0][other] < ranks[0][index]
                    c_before = ranks[2][other] < ranks[2][index]
                    pos, dims = positions[other], dims_by_index[other]
                    if a_before and not c_before:
                        x = max(x, pos[0] + dims[0])
                    elif not a_before and c_before:
                        y = max(y, pos[1] + dims[1])
                    else:
                        z = max(z, pos[2] + dims[2])
                positions[index] = (x, y, z)
                placed.append(index)
        return ordered, dims_by_index, positions

    def _extract_absolute_packing(self, ordered, dims_by_index, positions,
                                  container: Dims) -> List[Placement]:
        """Extract a profitable feasible subset from absolute coordinates."""
        if self.penalize_overlaps:
            return [Placement(self.customers[i], positions[i], dims_by_index[i])
                    for i in ordered]
        evaluation_order = sorted(ordered, key=lambda index: (
            -self.instance["revenues"][self.customers[index]], index))
        weights = self.instance.get("weights", {})
        capacity = self.instance.get("weight_capacity")
        load = 0.0
        packing = []
        for index in evaluation_order:
            customer = self.customers[index]
            pos, dims = positions[index], dims_by_index[index]
            weight = float(weights.get(customer, 0.0))
            if any(pos[axis] < 0 or pos[axis] + dims[axis] > container[axis]
                   for axis in range(3)):
                continue
            if capacity is not None and load + weight > float(capacity) + 1e-9:
                continue
            placement = Placement(customer, pos, dims)
            if any(self._overlaps(pos, dims, other) for other in packing):
                continue
            packing.append(placement)
            load += weight
        return packing

    def _solve_sequence_triple(self, customers: Iterable[int], container: Dims,
                               genome: tuple) -> List[Placement]:
        """Decode an Egeblad--Pisinger sequence triple into a compact packing."""
        ordered, dims_by_index, positions = self._sequence_triple_state(
            customers, container, genome)
        if not ordered:
            return []

        if self.absolute_relaxation_steps > 0 and self._mlx_relax is not None:
            mlx_positions = self._mlx_relax(
                [[positions[index] for index in ordered]],
                [[dims_by_index[index] for index in ordered]],
                [[float(self.instance["revenues"][self.customers[index]])
                  for index in ordered]],
                [container], [[True] * len(ordered)],
                self.absolute_relaxation_steps)[0]
            positions = {index: tuple(mlx_positions[position])
                         for position, index in enumerate(ordered)}
        elif (self.absolute_relaxation_steps > 0 and self._native is not None
                and hasattr(self._native, "absolute_relax")):
            profits = {index: float(self.instance["revenues"][self.customers[index]])
                       for index in ordered}
            positions = self._native.absolute_relax(
                ordered, dims_by_index, profits, container, positions,
                self.absolute_relaxation_steps)

        if self.absolute_relaxation_steps > 0 or self.penalize_overlaps:
            return self._extract_absolute_packing(
                ordered, dims_by_index, positions, container)

        # Sequence triples are non-overlapping by construction; retain B order.
        weights = self.instance.get("weights", {})
        capacity = self.instance.get("weight_capacity")
        load, packing = 0.0, []
        for index in ordered:
            customer = self.customers[index]
            pos, dims = positions[index], dims_by_index[index]
            weight = float(weights.get(customer, 0.0))
            if any(pos[axis] + dims[axis] > container[axis] for axis in range(3)):
                continue
            if capacity is None or load + weight <= float(capacity) + 1e-9:
                packing.append(Placement(customer, pos, dims))
                load += weight
        return packing

    def _route_cost(self, route: List[int]) -> float:
        return sum(self.instance["costs"][(a, b)] for a, b in zip(route, route[1:]))

    def _two_opt(self, route: List[int]) -> List[int]:
        """Best-improvement 2-opt, evaluated exactly (also valid for directed costs)."""
        if len(route) < 5:
            return route
        if self._native is not None:
            return self._native.two_opt(route, self.instance["costs"])
        route = list(route)
        current_cost = self._route_cost(route)
        while True:
            best_cost, best_route = current_cost, None
            for left in range(1, len(route) - 2):
                for right in range(left + 1, len(route) - 1):
                    trial = route[:left] + list(reversed(route[left:right + 1])) + route[right + 1:]
                    trial_cost = self._route_cost(trial)
                    if trial_cost < best_cost - 1e-9:
                        best_cost, best_route = trial_cost, trial
            if best_route is None:
                return route
            route, current_cost = best_route, best_cost

    def _finish_decode(self, candidate: Candidate, routes, packing) -> Solution:
        """Finalize routes/objective from already decoded vehicle packings."""
        for k in routes:
            accepted = {p.customer for p in packing[k]}
            routes[k] = [0] + [self.customers[idx] for idx in candidate.order
                               if self.customers[idx] in accepted]
        cost = 0.0
        served = []
        for k in routes:
            if len(routes[k]) > 1:
                routes[k].append(0)
                if self.routing_enabled:
                    routes[k] = self._two_opt(routes[k])
                served.extend(routes[k][1:-1])
                if self.routing_enabled:
                    cost += sum(self.instance["costs"][(a, b)]
                                for a, b in zip(routes[k], routes[k][1:]))
        revenue = sum(self.instance["revenues"][i] for i in served)
        solution = Solution(revenue - cost, revenue, cost, routes, packing,
                            sorted(served), candidate.assignment, candidate.order,
                            absolute_backend=(
                                "mlx" if self._mlx_relax is not None else "native")
                            if self.absolute_relaxation_steps > 0 or self.penalize_overlaps else None)
        if self.penalize_overlaps:
            overlap = boundary = capacity_violation = 0.0
            invalid_customers = set()
            overlapping_customers = set()
            boundary_distance = 0.0
            weights = self.instance.get("weights", {})
            capacity = self.instance.get("weight_capacity")
            for vehicle, placements in packing.items():
                container = self.instance["vehicles"][vehicle]
                native_overlap = (_FAST_GEOMETRY is not None and _FAST_GEOMETRY.supported(placements))
                if native_overlap:
                    overlap, hit = _FAST_GEOMETRY.overlap(placements, overlap)
                    invalid_customers.update(hit); overlapping_customers.update(hit)
                for j, box in enumerate(placements):
                    boundary_distance += sum(max(0.0, -box.position[a]) ** 2 +
                        max(0.0, box.position[a] + box.dims[a] - container[a]) ** 2 for a in range(3))
                    inside = math.prod(max(0.0, min(box.position[a] + box.dims[a],
                                      container[a]) - max(box.position[a], 0.0))
                                       for a in range(3))
                    boundary += max(0.0, math.prod(box.dims) - inside)
                    if any(box.position[a] < 0 or box.position[a] + box.dims[a] > container[a] for a in range(3)):
                        invalid_customers.add(box.customer)
                    if not native_overlap:
                        for other in placements[:j]:
                            pair_overlap = math.prod(max(0.0,
                                min(box.position[a] + box.dims[a],
                                    other.position[a] + other.dims[a])
                                - max(box.position[a], other.position[a])) for a in range(3))
                            overlap += pair_overlap
                            if pair_overlap > 0:
                                invalid_customers.update((box.customer, other.customer))
                                overlapping_customers.update((box.customer, other.customer))
                if capacity is not None:
                    if sum(weights.get(p.customer, 0.0) for p in placements) > float(capacity) + 1e-9:
                        invalid_customers.update(p.customer for p in placements)
                    capacity_violation += max(0.0, sum(weights.get(p.customer, 0.0)
                        for p in placements) - float(capacity)) / max(float(capacity), 1.0)
            penalty = self.overlap_penalty * (overlap + boundary)
            penalty += 1.1 * sum(self.instance["revenues"].values()) * capacity_violation
            if self.penalty_mode == "profit":
                penalty = sum(self.instance["revenues"][i] for i in invalid_customers)
            penalty += self.boundary_strength * boundary_distance
            violation = overlap + boundary + capacity_violation
            solution = replace(solution, objective=revenue - cost - penalty,
                is_feasible=violation <= 1e-9, constraint_violation=violation,
                overlap_violation=overlap, overlap_box_count=len(overlapping_customers),
                boundary_violation=boundary,
                capacity_violation=capacity_violation)
        if len(self._cache) >= self.cache_size:
            self._cache.clear()
        self._cache[candidate] = solution
        return solution

    def decode(self, candidate: Candidate, *, deadline: Optional[float] = None) -> Solution:
        cached = self._cache.get(candidate)
        if cached is not None:
            return cached
        routes = {k: [0] for k in range(1, self.m + 1)}
        packing: Dict[int, List[Placement]] = {k: [] for k in routes}
        for idx, k in enumerate(candidate.assignment):
            if k < 1 or k > self.m:
                continue
            customer = self.customers[idx]
            routes[k].append(customer)

        # Each vehicle subproblem chooses its own profitable, weight-feasible
        # 3-D subset. Candidate order is retained only for routing that subset.
        for k in routes:
            customers = routes[k][1:]
            if candidate.absolute_positions and candidate.packing_genome:
                container = tuple(self.instance["vehicles"][k])
                ordered, dims, _ = self._sequence_triple_state(
                    customers, container, candidate.packing_genome[k - 1])
                positions = {index: candidate.absolute_positions[k - 1][index]
                             for index in ordered}
                packing[k] = self._extract_absolute_packing(
                    ordered, dims, positions, container)
            elif candidate.packing_genome:
                packing[k] = self._solve_sequence_triple(
                    customers, tuple(self.instance["vehicles"][k]),
                    candidate.packing_genome[k - 1])
            else:
                packing[k] = self._solve_knapsack(customers, tuple(self.instance["vehicles"][k]), deadline=deadline)
        result = self._finish_decode(candidate, routes, packing)
        if deadline is not None and time.monotonic() >= deadline:
            self._cache.pop(candidate, None)  # Allow a later call to improve a timed-out decode.
        return result

    def decode_many(self, candidates: Sequence[Candidate]) -> List[Solution]:
        """Decode a candidate population with one padded MLX relaxation call."""
        if self._mlx_relax is None or self.absolute_relaxation_steps <= 0:
            return [self.decode(candidate) for candidate in candidates]
        results: List[Optional[Solution]] = [None] * len(candidates)
        records = []
        jobs = []
        for candidate_index, candidate in enumerate(candidates):
            cached = self._cache.get(candidate)
            if cached is not None:
                results[candidate_index] = cached
                continue
            if not candidate.packing_genome or candidate.absolute_positions:
                results[candidate_index] = self.decode(candidate)
                continue
            routes = {k: [0] for k in range(1, self.m + 1)}
            packing = {k: [] for k in routes}
            for index, vehicle in enumerate(candidate.assignment):
                if 1 <= vehicle <= self.m:
                    routes[vehicle].append(self.customers[index])
            record_index = len(records)
            records.append((candidate_index, candidate, routes, packing))
            for vehicle in routes:
                container = tuple(self.instance["vehicles"][vehicle])
                ordered, dims, positions = self._sequence_triple_state(
                    routes[vehicle][1:], container,
                    candidate.packing_genome[vehicle - 1])
                jobs.append((record_index, vehicle, container, ordered, dims, positions))

        if jobs:
            # Fixed customer count prevents shape-dependent MLX recompilation.
            width = len(self.customers)
            batch_positions, batch_dims, batch_profits = [], [], []
            batch_containers, batch_active = [], []
            for _, _, container, ordered, dims, positions in jobs:
                padding = width - len(ordered)
                batch_positions.append([positions[index] for index in ordered]
                                       + [(0.0, 0.0, 0.0)] * padding)
                batch_dims.append([dims[index] for index in ordered] + [(0, 0, 0)] * padding)
                batch_profits.append([
                    float(self.instance["revenues"][self.customers[index]])
                    for index in ordered] + [0.0] * padding)
                batch_containers.append(container)
                batch_active.append([True] * len(ordered) + [False] * padding)
            relaxed = self._mlx_relax(
                batch_positions, batch_dims, batch_profits, batch_containers,
                batch_active, self.absolute_relaxation_steps)
            for job_index, (record_index, vehicle, container, ordered, dims, _) in enumerate(jobs):
                positions = {index: tuple(relaxed[job_index][position])
                             for position, index in enumerate(ordered)}
                records[record_index][3][vehicle] = self._extract_absolute_packing(
                    ordered, dims, positions, container)

        for candidate_index, candidate, routes, packing in records:
            results[candidate_index] = self._finish_decode(candidate, routes, packing)
        return [solution for solution in results if solution is not None]


def _initial_candidate(decoder: Decoder, rng: random.Random) -> Candidate:
    n = len(decoder.customers)
    order = list(range(n))
    # Revenue density is a strong seed, random noise supplies diversity.
    volumes = decoder.instance["items"]
    revenues = decoder.instance["revenues"]
    order.sort(key=lambda j: revenues[decoder.customers[j]] /
               math.prod(volumes[decoder.customers[j]]) * rng.uniform(.7, 1.3), reverse=True)
    # Distribute large boxes and weight across vehicles. This produces useful,
    # packable starting partitions instead of overwhelmingly infeasible noise.
    assignment = [0] * n
    loads = [0.0] * (decoder.m + 1)
    counts = [0] * (decoder.m + 1)
    weights = decoder.instance.get("weights", {})
    packing_order = sorted(range(n),
                           key=lambda j: (-math.prod(volumes[decoder.customers[j]]),
                                          -weights.get(decoder.customers[j], 0), rng.random()))
    for j in packing_order:
        customer = decoder.customers[j]
        weight = weights.get(customer, 0.0)
        feasible = list(range(1, decoder.m + 1))
        # A little randomness maintains population diversity while favoring balance.
        feasible.sort(key=lambda k: (counts[k], loads[k] + rng.random() * max(1, weight)))
        k = rng.choice(feasible[:min(2, len(feasible))])
        assignment[j] = k
        loads[k] += weight
        counts[k] += 1
    genomes = []
    for _ in range(decoder.m):
        sequences = []
        for _ in range(3):
            sequence = list(range(n))
            rng.shuffle(sequence)
            sequences.append(tuple(sequence))
        orientations = tuple(rng.randrange(len(_orientations(
            decoder.instance["items"][decoder.customers[index]], decoder.instance.get('allow_rotations', True)))) for index in range(n))
        genomes.append((*sequences, orientations))
    return Candidate(tuple(assignment), tuple(order), tuple(genomes))


def _random_absolute_candidate(decoder: Decoder, rng: random.Random) -> Candidate:
    """Unbiased assignments/orientations and independent uniform coordinates."""
    n = len(decoder.customers)
    order = list(range(n))
    rng.shuffle(order)
    genomes, positions = [], []
    sequence = tuple(range(n))  # Unused by the absolute-coordinate decoder.
    for vehicle in range(1, decoder.m + 1):
        container = decoder.instance["vehicles"][vehicle]
        orientations, coordinates = [], []
        for customer in decoder.customers:
            choices = _orientations(decoder.instance["items"][customer], decoder.instance.get('allow_rotations', True))
            orientation = rng.randrange(len(choices))
            orientations.append(orientation)
            coordinates.append(tuple(rng.uniform(0.0, max(0.0, container[a] -
                choices[orientation][a])) for a in range(3)))
        genomes.append((sequence, sequence, sequence, tuple(orientations)))
        positions.append(tuple(coordinates))
    return Candidate(tuple(rng.randint(1, decoder.m) for _ in range(n)),
                     tuple(order), tuple(genomes), tuple(positions))


def _fresh_reinsertions(old: Candidate, proposal: Candidate, decoder: Decoder,
                        rng: random.Random) -> Candidate:
    """Refresh only newly selected boxes; the caller performs normal acceptance."""
    positions = [list(row) for row in proposal.absolute_positions]
    for box, (before, after) in enumerate(zip(old.assignment, proposal.assignment)):
        if before == 0 and after > 0:
            dims = _orientations(decoder.instance["items"][decoder.customers[box]], decoder.instance.get('allow_rotations', True))[
                proposal.packing_genome[after - 1][3][box]]
            container = decoder.instance["vehicles"][after]
            positions[after - 1][box] = tuple(rng.uniform(0.0, max(0.0, container[a]-dims[a]))
                                             for a in range(3))
    return replace(proposal, absolute_positions=tuple(tuple(row) for row in positions))


def _absolute_neighbor(c: Candidate, decoder: Decoder, rng: random.Random) -> Candidate:
    """Move coordinates directly, retaining them across discrete mutations."""
    if rng.random() < 0.6:
        box = rng.randrange(len(c.assignment))
        if c.assignment[box] == 0:
            return c
        vehicle = c.assignment[box]
        positions = [list(row) for row in c.absolute_positions]
        container = decoder.instance["vehicles"][vehicle]
        dims = _orientations(decoder.instance["items"][decoder.customers[box]], decoder.instance.get('allow_rotations', True))[
            c.packing_genome[vehicle - 1][3][box]]
        old = positions[vehicle - 1][box]
        moved = tuple(old[a] + rng.gauss(0.0, 3.0) for a in range(3))
        positions[vehicle - 1][box] = (tuple(min(max(0.0, moved[a]),
            max(0.0, container[a] - dims[a])) for a in range(3))
            if decoder.clip_bounds else moved)
        return replace(c, absolute_positions=tuple(tuple(row) for row in positions))
    # Reuse assignment, route and rotation moves, with sequence moves disabled.
    proposal = _neighbor(replace(c, absolute_positions=()), decoder, rng,
                         absolute_discrete=True)
    return _fresh_reinsertions(c, replace(proposal, absolute_positions=c.absolute_positions), decoder, rng)


def _empty_candidate(decoder: Decoder) -> Candidate:
    n = len(decoder.customers)
    sequence = tuple(range(n))
    genome = tuple((sequence, sequence, sequence, (0,) * n) for _ in range(decoder.m))
    return Candidate((0,) * n, sequence, genome)


def _seed_genome_from_greedy(candidate: Candidate, decoder: Decoder,
                             rng: random.Random) -> Candidate:
    """Translate a strong greedy layout into an initial sequence-triple state."""
    legacy = Candidate(candidate.assignment, candidate.order)
    solution = decoder.decode(legacy)
    n = len(decoder.customers)
    genomes = []
    for vehicle in range(1, decoder.m + 1):
        by_customer = {placement.customer: placement
                       for placement in solution.packing[vehicle]}

        def coordinates(index: int) -> tuple:
            placement = by_customer.get(decoder.customers[index])
            if placement is None:
                # Unpacked items trail the seed while retaining randomized diversity.
                return (10**12, 10**12, 10**12, rng.random())
            return (*placement.position, 0.0)

        a = tuple(sorted(range(n), key=lambda i: (
            coordinates(i)[0], -coordinates(i)[1], -coordinates(i)[2], coordinates(i)[3])))
        b = tuple(sorted(range(n), key=lambda i: (
            coordinates(i)[0], coordinates(i)[1], coordinates(i)[2], coordinates(i)[3])))
        c = tuple(sorted(range(n), key=lambda i: (
            -coordinates(i)[0], coordinates(i)[1], -coordinates(i)[2], coordinates(i)[3])))
        orientations = [0] * n
        for index, customer in enumerate(decoder.customers):
            placement = by_customer.get(customer)
            if placement is not None:
                orientations[index] = _orientations(
                    decoder.instance["items"][customer], decoder.instance.get('allow_rotations', True)).index(placement.dims)
        genomes.append((a, b, c, tuple(orientations)))
    return Candidate(candidate.assignment, candidate.order, tuple(genomes))


def _best_initial(decoder: Decoder, rng: random.Random, samples: int = 12) -> Candidate:
    candidates = [_initial_candidate(decoder, rng) for _ in range(samples)]
    legacy_best = max(candidates, key=lambda candidate: decoder.decode(
        Candidate(candidate.assignment, candidate.order)).objective)
    candidates[0] = _seed_genome_from_greedy(legacy_best, decoder, rng)
    return max(candidates, key=lambda candidate: decoder.decode(candidate).objective)


def _neighbor(c: Candidate, decoder: Decoder, rng: random.Random,
              absolute_discrete: bool = False) -> Candidate:
    if c.absolute_positions:
        return _absolute_neighbor(c, decoder, rng)
    m = decoder.m
    assignment, order = list(c.assignment), list(c.order)
    genomes = [[list(part) for part in genome] for genome in c.packing_genome]
    move = rng.choice((0, 1, 2, 3, 4, 5, 6, 12)) if absolute_discrete else rng.randrange(13 if genomes else 7)
    if move == 0:
        i = rng.randrange(len(assignment))
        choices = [k for k in range(m + 1) if k != assignment[i]]
        assignment[i] = rng.choice(choices)
    elif move == 1 and len(order) > 1:
        i, j = rng.sample(range(len(order)), 2)
        order[i], order[j] = order[j], order[i]
    elif move == 2 and len(order) > 2:
        i, j = sorted(rng.sample(range(len(order)), 2))
        order[i:j + 1] = reversed(order[i:j + 1])
    elif move == 3:
        i = rng.randrange(len(assignment))
        assignment[i] = 0 if assignment[i] else rng.randint(1, m)
    elif move == 4 and len(assignment) > 1:
        # Same-shape exchange preserves geometric feasibility and changes routes.
        different = [(i, j) for i in range(len(assignment)) for j in range(i + 1, len(assignment))
                     if assignment[i] != assignment[j]
                     and decoder.instance["items"][decoder.customers[i]] ==
                         decoder.instance["items"][decoder.customers[j]]]
        if different:
            i, j = rng.choice(different)
            assignment[i], assignment[j] = assignment[j], assignment[i]
    elif move < 7 and len(order) > 1:
        if move == 6:
            # General cross-tour exchange can alter the packing pattern; the
            # decoder admits it only when both resulting loads remain feasible.
            different = [(i, j) for i in range(len(assignment)) for j in range(i + 1, len(assignment))
                         if assignment[i] != assignment[j]]
            if different:
                i, j = rng.choice(different)
                assignment[i], assignment[j] = assignment[j], assignment[i]
        else:
            # Relocate a visit priority (more effective than a swap for route sequencing).
            i, j = rng.sample(range(len(order)), 2)
            value = order.pop(i)
            order.insert(j, value)
    elif genomes and assignment:
        vehicle = rng.randrange(m)
        i, j = (rng.sample(range(len(assignment)), 2) if len(assignment) > 1
                else (0, 0))
        if move == 7:
            sequences = (rng.randrange(3),)
        elif move == 8:
            sequences = (0, 1)
        elif move == 9:
            sequences = (0, 2)
        elif move == 10:
            sequences = (1, 2)
        elif move == 11:
            sequences = (0, 1, 2)
        else:
            sequences = ()
        for sequence in sequences:
            a, b = genomes[vehicle][sequence].index(i), genomes[vehicle][sequence].index(j)
            genomes[vehicle][sequence][a], genomes[vehicle][sequence][b] = (
                genomes[vehicle][sequence][b], genomes[vehicle][sequence][a])
        if move == 12:
            index = i
            count = len(_orientations(decoder.instance["items"][decoder.customers[index]], decoder.instance.get('allow_rotations', True)))
            choices = [orientation for orientation in range(count)
                       if orientation != genomes[vehicle][3][index]]
            if choices:
                genomes[vehicle][3][index] = rng.choice(choices)
    packed_genomes = tuple(tuple(tuple(part) for part in genome) for genome in genomes)
    # Ordinary moves invalidate absolute coordinates; the next GPU block will
    # restart from the mutated sequence representation.
    return Candidate(tuple(assignment), tuple(order), packed_genomes)


def _cooperative_neighbor(c: Candidate, peer: Candidate, peer_served: set[int],
                          decoder: Decoder, rng: random.Random) -> Candidate:
    """Import one box's assignment and sequence-triple context from a peer.

    A selected box follows the peer's vehicle assignment.  If the peer does
    not select it, the querying chain tries a random (nonzero) vehicle instead.
    Its orientation and predecessor in each of the peer's three packing
    sequences are copied into the recipient's target-container genome.  This
    remains an effective move when there is only one container.
    Decoding and the querying chain's normal Metropolis test remain responsible
    for feasibility and acceptance, respectively.
    """
    assignment = list(c.assignment)
    box = rng.randrange(len(assignment))
    customer = decoder.customers[box]
    peer_selected = customer in peer_served
    target_vehicle = (peer.assignment[box] if peer_selected
                      else rng.randint(1, decoder.m))
    assignment[box] = target_vehicle

    if not c.packing_genome or not peer.packing_genome:
        return Candidate(tuple(assignment), c.order, c.packing_genome)

    source_vehicle = peer.assignment[box] if peer_selected else target_vehicle
    genomes = [[list(part) for part in genome] for genome in c.packing_genome]
    source = peer.packing_genome[source_vehicle - 1]
    target = genomes[target_vehicle - 1]
    for sequence_index in range(3):
        peer_sequence = source[sequence_index]
        peer_position = peer_sequence.index(box)
        predecessor = None if peer_position == 0 else peer_sequence[peer_position - 1]
        target_sequence = target[sequence_index]
        target_sequence.remove(box)
        insert_at = (0 if predecessor is None
                     else target_sequence.index(predecessor) + 1)
        target_sequence.insert(insert_at, box)
    target[3][box] = source[3][box]
    packed_genomes = tuple(tuple(tuple(part) for part in genome) for genome in genomes)
    if c.absolute_positions and peer.absolute_positions:
        positions = [list(row) for row in c.absolute_positions]
        positions[target_vehicle - 1][box] = peer.absolute_positions[source_vehicle - 1][box]
        proposal = Candidate(tuple(assignment), c.order, packed_genomes,
                             tuple(tuple(row) for row in positions))
        return _fresh_reinsertions(c, proposal, decoder, rng)
    return Candidate(tuple(assignment), c.order, packed_genomes)


_SA_WORKER_DECODER: Optional[Decoder] = None


def _initialize_sa_worker(instance: dict, absolute_relaxation_steps: int = 0,
                          absolute_backend: str = "auto", penalty_mode: str = "volume",
                          clip_bounds: bool = True, boundary_strength: float = 1.0, overlap_penalty_multiplier: float = 1.0) -> None:
    """Create one persistent decoder (and cache) in each worker process."""
    global _SA_WORKER_DECODER
    _SA_WORKER_DECODER = Decoder(instance,
                                 absolute_relaxation_steps=absolute_relaxation_steps,
                                 absolute_backend=absolute_backend, penalize_overlaps=True,
                                 penalty_mode=penalty_mode, clip_bounds=clip_bounds, boundary_strength=boundary_strength,
                                 overlap_penalty_multiplier=overlap_penalty_multiplier)


def _validated_feasible(instance: dict, solution: Solution) -> Optional[Solution]:
    """Independently validate geometry/routes before publishing an archive entry."""
    if solution.is_feasible is False:
        return None
    clean = replace(solution, objective=solution.revenue - solution.travel_cost,
                    is_feasible=True, constraint_violation=0.0, overlap_violation=0.0,
                    boundary_violation=0.0, capacity_violation=0.0, overlap_box_count=0,
                    population_members=(), best_feasible_solution=None, best_penalized_solution=None)
    try:
        validate_solution(instance, clean)
    except ValueError:
        return None
    return clean


def _recover_feasible_packing(instance: dict, solution: Solution) -> Optional[Solution]:
    """Extract a feasible subset without moving boxes or changing the search state.

    Greedily remove the lowest revenue per resolved conflict, then add back any
    removed boxes that fit. This approximates minimum lost revenue; it is not an
    exact weighted vertex-cover solver. Boundary violations require removal.
    """
    decoder = Decoder(instance, absolute_backend="native")
    revenues = instance["revenues"]
    weights = instance.get("weights", {})
    capacity = instance.get("weight_capacity")
    packing = {}
    for vehicle, placements in solution.packing.items():
        container = instance["vehicles"][vehicle]
        boxes = {p.customer: p for p in placements
                 if revenues[p.customer] > 0 and all(
                     p.position[a] >= 0 and p.position[a] + p.dims[a] <= container[a]
                     for a in range(3))}
        conflicts = {i: set() for i in boxes}
        ids = list(boxes)
        for offset, i in enumerate(ids):
            for j in ids[:offset]:
                if decoder._overlaps(boxes[i].position, boxes[i].dims, boxes[j]):
                    conflicts[i].add(j)
                    conflicts[j].add(i)
        kept = set(boxes)
        while True:
            degrees = {i: len(conflicts[i] & kept) for i in kept}
            candidates = [i for i in kept if degrees[i]]
            if not candidates:
                break
            kept.remove(min(candidates, key=lambda i: (revenues[i] / degrees[i], revenues[i], i)))
        if capacity is not None:
            load = sum(weights.get(i, 0.0) for i in kept)
            while load > float(capacity) + 1e-9:
                victim = min((i for i in kept if weights.get(i, 0.0) > 0),
                             key=lambda i: (revenues[i] / weights[i], i))
                kept.remove(victim)
                load -= weights[victim]
        # A removed neighbor can become admissible after subsequent removals.
        load = sum(weights.get(i, 0.0) for i in kept)
        for i in sorted(boxes.keys() - kept, key=lambda i: (-revenues[i], i)):
            if conflicts[i] & kept:
                continue
            if capacity is not None and load + weights.get(i, 0.0) > float(capacity) + 1e-9:
                continue
            kept.add(i)
            load += weights.get(i, 0.0)
        packing[vehicle] = [p for p in placements if p.customer in kept]
    assigned = {p.customer: k for k, boxes in packing.items() for p in boxes}
    candidate = Candidate(tuple(assigned.get(i, 0) for i in decoder.customers), solution.order)
    recovered = decoder._finish_decode(candidate, {k: [] for k in packing}, packing)
    recovered.archive_recovered = len(recovered.served) < len(solution.served)
    return _validated_feasible(instance, recovered)


def _run_sa_block(task: tuple) -> tuple[Candidate, Solution, Solution, Optional[Solution]]:
    """Run a decentralized block for one chain in a worker process."""
    candidate, steps, temperature, seed = task
    decoder = _SA_WORKER_DECODER
    if decoder is None:  # Also makes the helper usable without a process pool.
        raise RuntimeError("SA worker decoder was not initialized")
    rng = random.Random(seed)
    current = decoder.decode(candidate)
    best = current
    feasible = _validated_feasible(decoder.instance, current)
    for _ in range(steps):
        nxt = _neighbor(candidate, decoder, rng)
        nxt_s = decoder.decode(nxt)
        delta = nxt_s.objective - current.objective
        if delta >= 0 or rng.random() < math.exp(delta / max(temperature, 1e-12)):
            candidate, current = nxt, nxt_s
        valid = _validated_feasible(decoder.instance, nxt_s)
        if valid is not None and (feasible is None or valid.objective > feasible.objective):
            feasible = valid
        if nxt_s.objective > best.objective:
            best = nxt_s
    return candidate, current, best, feasible


def _run_mlx_absolute_block(population, decoder: Decoder, steps: int,
                            temperature: float, rng: random.Random, compaction_bias: float = 0.0,
                            force_acceptance: str = "original", force_strength: float = 3.0,
                            rotation_probability: float = 0.1, dispatch: str = "staged", overlap_directed_probability: float = 0.0, single_axis_probability: float = 0.0,
                            snap_probability: float = 0.0, swap_probability: float = 0.0,
                            selection_swap_probability: float = 0.0,
                            compaction_probability: float = 0.0,
                            large_move_probability: float = 0.0,
                            large_move_scale: float = 3.0):
    """Keep routing-free single-container SA state on Metal for a whole block."""
    from mlx_relaxation import anneal_population
    if not decoder.instance.get("allow_rotations", True):
        rotation_probability = 0.0

    n = len(decoder.customers)
    positions_batch, dimensions_batch, active_batch = [], [], []
    profits = [float(decoder.instance["revenues"][customer])
               for customer in decoder.customers]
    overlap_penalty = decoder.overlap_penalty
    container = tuple(decoder.instance["vehicles"][1])
    for candidate in population:
        genome = candidate.packing_genome[0]
        dimensions = []
        for index, customer in enumerate(decoder.customers):
            choices = _orientations(decoder.instance["items"][customer], decoder.instance.get('allow_rotations', True))
            dimensions.append(choices[genome[3][index] % len(choices)])
        if candidate.absolute_positions:
            positions = list(candidate.absolute_positions[0])
        else:
            assigned = [decoder.customers[index] for index, vehicle
                        in enumerate(candidate.assignment) if vehicle == 1]
            ordered, _, decoded_positions = decoder._sequence_triple_state(
                assigned, container, genome)
            positions = [(0.0, 0.0, 0.0)] * n
            for index in ordered:
                positions[index] = decoded_positions[index]
        positions_batch.append(positions)
        dimensions_batch.append(dimensions)
        active_batch.append([vehicle == 1 for vehicle in candidate.assignment])

    if force_acceptance == "original":
        annealer = anneal_population
        extra = {"compaction_bias": compaction_bias, "dispatch": dispatch,
                 "overlap_directed_probability": overlap_directed_probability,
                 "single_axis_probability": single_axis_probability,
                 "snap_probability": snap_probability,
                 "swap_probability": swap_probability,
                 "selection_swap_probability": selection_swap_probability,
                 "compaction_probability": compaction_probability,
                 "large_move_probability": large_move_probability,
                 "large_move_scale": large_move_scale}
    else:
        from mlx_force_sa import anneal_force_population
        annealer = anneal_force_population
        extra = {"mode": force_acceptance, "strength": force_strength}
    (current_pos, current_active, best_pos, best_active, energies, _, acceptance,
     current_dims, best_dims, feasible_data) = annealer(
        positions_batch, dimensions_batch, [profits] * len(population),
        [container] * len(population), active_batch, steps, temperature,
        rng.getrandbits(31), overlap_penalty=overlap_penalty,
        penalty_mode=decoder.penalty_mode, clip_bounds=decoder.clip_bounds,
        boundary_strength=decoder.boundary_strength, rotation_probability=rotation_probability,
        return_dimensions=True, return_feasible=True, **extra)

    def candidates_from(raw_positions, raw_active, raw_dims):
        result = []
        for candidate, positions, active, dimensions in zip(population, raw_positions, raw_active, raw_dims):
            orientations = []
            for customer, dims in zip(decoder.customers, dimensions):
                choices = _orientations(decoder.instance["items"][customer], decoder.instance.get('allow_rotations', True))
                # MLX coordinates/dimensions are float32; recover the exact stored orientation.
                orientations.append(min(range(len(choices)), key=lambda j:
                    sum(abs(choices[j][a] - dims[a]) for a in range(3))))
            genome = (*candidate.packing_genome[0][:3], tuple(orientations))
            result.append(Candidate(tuple(1 if selected else 0 for selected in active),
                candidate.order, (genome,), (tuple(tuple(p) for p in positions),)))
        return result

    current_candidates = candidates_from(current_pos, current_active, current_dims)
    best_candidates = candidates_from(best_pos, best_active, best_dims)
    current_solutions = [replace(solution, acceptance_rate=float(rate),
                                 penalized_energy=float(energy))
                         for solution, rate, energy in zip(
                             decoder.decode_many(current_candidates), acceptance, energies)]
    best_solutions = decoder.decode_many(best_candidates)
    fp, fd, fa = feasible_data
    feasible_solutions = [_validated_feasible(decoder.instance, value) for value in
        decoder.decode_many(candidates_from(fp, fa, fd))]
    return [(candidate, solution,
             best_solution if best_solution.objective > solution.objective else solution, feasible)
            for candidate, solution, best_solution, feasible in
            zip(current_candidates, current_solutions, best_solutions, feasible_solutions)]


def simulated_annealing(instance: dict, iterations: int = 20_000,
                        initial_temperature: Optional[float] = None,
                        cooling_rate: float = .9995, seed: Optional[int] = None,
                        time_limit: Optional[float] = None,
                        progress_callback: ProgressCallback = None,
                        progress_interval: int = 1_000,
                        temperature_control: TemperatureControl = None,
                        population_size: int = 50,
                        cotrans_probability: float = .1,
                        cooperative_interval: int = 100,
                        parallel_workers: int = 0,
                        absolute_relaxation_steps: int = 0,
                        absolute_backend: str = "auto",
                        stop_callback: StopCallback = None,
                        mlx_compaction_bias: float = 0.0,
                        capture_population: bool = False,
                        force_acceptance: str = "original",
                        force_strength: float = 3.0,
                        penalty_mode: str = "volume", clip_bounds: bool = True,
                        boundary_strength: float = 1.0,
                        rotation_probability: float = 0.1, dispatch: str = "staged",
                        overlap_penalty_multiplier: float = 1.0,
                        overlap_directed_probability: float = 0.0,
                        single_axis_probability: float = 0.0,
                        snap_probability: float = 0.0,
                        swap_probability: float = 0.0,
                        selection_swap_probability: float = 0.0,
                        compaction_probability: float = 0.0,
                        large_move_probability: float = 0.0,
                        large_move_scale: float = 3.0, allow_rotations=None) -> Solution:
    """Solve with a cooperative population of simulated-annealing chains.

    Chains run ``cooperative_interval`` decentralized transitions at the shared
    temperature, then synchronize for a cooperative round.  In that round each
    chain asks a random peer about one box with ``cotrans_probability``.
    Acceptance always depends on the querying chain's local objective delta.
    ``parallel_workers=0`` uses the available CPU count; 1 runs serially.
    Positive ``absolute_relaxation_steps`` applies experimental unrestricted
    coordinate relaxation after sequence decoding; zero disables it.
    ``mlx_compaction_bias`` adds a lower-wall drift in coordinate units to half
    of MLX translations; zero preserves unbiased proposals. It requires the
    single-container routing-free MLX path.
    """
    instance = rotation_policy(instance, allow_rotations)
    if not math.isfinite(overlap_penalty_multiplier) or overlap_penalty_multiplier <= 0:
        raise ValueError("overlap_penalty_multiplier must be finite and positive")
    if penalty_mode == "profit" and overlap_penalty_multiplier != 1:
        raise ValueError("The overlap penalty multiplier applies to volume mode; use 1 for profit mode")
    if not math.isfinite(overlap_directed_probability) or not 0 <= overlap_directed_probability <= 1:
        raise ValueError("overlap_directed_probability must be between 0 and 1")
    if not math.isfinite(single_axis_probability) or not 0 <= single_axis_probability <= 1:
        raise ValueError("single_axis_probability must be between 0 and 1")
    mlx_move_probabilities = (snap_probability, swap_probability,
                              selection_swap_probability,
                              compaction_probability, large_move_probability)
    if any(not math.isfinite(value) or not 0 <= value <= 1
           for value in mlx_move_probabilities):
        raise ValueError("MLX move probabilities must be between 0 and 1")
    if (snap_probability + swap_probability + selection_swap_probability +
            compaction_probability > 1):
        raise ValueError("snap, position-swap, selection-swap, and compaction probabilities must sum to at most 1")
    if not math.isfinite(large_move_scale) or large_move_scale <= 0:
        raise ValueError("large_move_scale must be finite and positive")
    if any(mlx_move_probabilities) or large_move_scale != 3.0:
        if force_acceptance != "original" or absolute_backend == "native":
            raise ValueError("Snap, swap, compaction, and multi-scale moves require original MLX SA")
        absolute_backend = "mlx"
    if single_axis_probability:
        if force_acceptance != "original" or absolute_backend == "native":
            raise ValueError("Single-axis moves require original MLX SA")
        absolute_backend = "mlx"
    if overlap_directed_probability:
        if force_acceptance != "original" or absolute_backend == "native":
            raise ValueError("Overlap-directed moves require original MLX SA")
        absolute_backend = "mlx"
    if dispatch not in ("staged", "homogeneous"):
        raise ValueError("dispatch must be staged or homogeneous")
    if dispatch == "homogeneous":
        if force_acceptance != "original" or absolute_backend == "native":
            raise ValueError("Homogeneous dispatch is available only for original MLX SA")
        absolute_backend = "mlx"
    if not math.isfinite(rotation_probability) or not 0 <= rotation_probability <= 1:
        raise ValueError("rotation_probability must be between 0 and 1")
    if not math.isfinite(boundary_strength) or boundary_strength < 0:
        raise ValueError("boundary_strength must be finite and non-negative")
    if penalty_mode not in ("volume", "profit"):
        raise ValueError("penalty_mode must be volume or profit")
    if force_acceptance not in ("original", "box", "packing"):
        raise ValueError("force_acceptance must be original, box, or packing")
    if not math.isfinite(force_strength) or force_strength < 0:
        raise ValueError("force_strength must be finite and non-negative")
    if force_acceptance != "original":
        if absolute_backend == "native":
            raise ValueError("Force SA requires MLX")
        if mlx_compaction_bias:
            raise ValueError("Force SA uses force_strength instead of compaction bias")
        absolute_backend = "mlx"
    if population_size < 2:
        raise ValueError("population_size must be at least 2")
    if not 0 <= cotrans_probability <= 1:
        raise ValueError("cotrans_probability must be between 0 and 1")
    if cooperative_interval < 1:
        raise ValueError("cooperative_interval must be positive")
    if parallel_workers < 0:
        raise ValueError("parallel_workers must not be negative")
    if absolute_relaxation_steps < 0:
        raise ValueError("absolute_relaxation_steps must not be negative")
    if absolute_backend not in ("auto", "mlx", "native"):
        raise ValueError("absolute_backend must be 'auto', 'mlx', or 'native'")
    if not math.isfinite(mlx_compaction_bias) or mlx_compaction_bias < 0:
        raise ValueError("mlx_compaction_bias must be finite and non-negative")
    if mlx_compaction_bias:
        if instance["m"] != 1:
            raise ValueError("MLX compaction bias requires Trucks = 1")
        if float(instance.get("gamma", 1.0)) != 0.0:
            raise ValueError("MLX compaction bias requires Travel multiplier = 0 (gamma = 0)")
        if absolute_backend == "native":
            raise ValueError("MLX compaction bias requires Absolute backend = mlx or auto")
    if absolute_backend == "mlx":
        if instance["m"] != 1 or float(instance.get("gamma", 1.0)) != 0.0:
            raise ValueError("Standard SA MLX requires one container and gamma = 0")
        if instance.get("weight_capacity") is not None:
            raise ValueError("Standard SA MLX does not yet support weight capacity; select native")
    rng = random.Random(seed)
    decoder = Decoder(instance, absolute_relaxation_steps=absolute_relaxation_steps,
                      absolute_backend=absolute_backend, penalize_overlaps=True,
                                 penalty_mode=penalty_mode, clip_bounds=clip_bounds, boundary_strength=boundary_strength,
                                 overlap_penalty_multiplier=overlap_penalty_multiplier)
    if mlx_compaction_bias and decoder._mlx_relax is None:
        raise ValueError("MLX compaction bias requires an available MLX backend; auto selected native")
    population = [_random_absolute_candidate(decoder, rng) for _ in range(population_size)]
    current_solutions = decoder.decode_many(population)
    best = max(current_solutions, key=lambda solution: solution.objective)
    # Empty is a safe archive fallback, never a population member or proposal seed.
    best_feasible = _validated_feasible(instance, decoder.decode(_empty_candidate(decoder)))
    for value in current_solutions:
        valid = _validated_feasible(instance, value)
        if valid is not None and valid.objective > best_feasible.objective:
            best_feasible = valid
    recovery_source = best
    recovered = _recover_feasible_packing(instance, recovery_source)
    if recovered is not None and recovered.objective > best_feasible.objective:
        best_feasible = recovered
    temperature = (max(1.0, sum(instance["revenues"].values()) * .05)
                   if initial_temperature is None else float(initial_temperature))

    def snapshot(solution: Solution, step: int) -> Solution:
        served_counts = [len(value.served) for value in current_solutions]
        rates = [value.acceptance_rate for value in current_solutions
                 if value.acceptance_rate is not None]
        energies = [value.penalized_energy for value in current_solutions
                    if value.penalized_energy is not None]
        return replace(solution, search_steps=step, temperature=temperature,
                       best_feasible_solution=best_feasible, best_penalized_solution=best,
                       recovery_source_overlap=(recovery_source.overlap_box_count,
                           len(recovery_source.served), recovery_source.overlap_violation),
                       absolute_backend="mlx" if decoder._mlx_relax is not None else "native",
                       sa_dispatch=dispatch if decoder._mlx_relax is not None else "native",
                       population_members=tuple(current_solutions) if capture_population else (),
                       population_unique=len(set(population)),
                       population_served_range=(min(served_counts), max(served_counts)),
                       population_average_objective=(
                           sum(value.objective for value in current_solutions)
                           / population_size),
                       acceptance_rate=(sum(rates) / len(rates) if rates else None),
                       penalized_energy=(sum(energies) / len(energies)
                                         if energies else None))

    if progress_callback:
        progress_callback(snapshot(max(current_solutions, key=lambda s: s.objective), 0))
    started = time.monotonic()
    completed_steps = 0
    previous_round_mean = sum(s.objective for s in current_solutions) / population_size
    worker_count = parallel_workers or min(population_size, os.cpu_count() or 1)
    # Avoid process startup for tiny runs, which is especially useful to API callers
    # probing parameters and to the test suite.
    using_mlx = decoder._mlx_relax is not None
    gpu_resident_blocks = (using_mlx and not decoder.routing_enabled and decoder.m == 1
                           and instance.get("weight_capacity") is None)
    use_processes = (worker_count > 1 and iterations >= cooperative_interval
                     and not using_mlx)
    executor = (ProcessPoolExecutor(max_workers=worker_count,
                                    initializer=_initialize_sa_worker,
                                    initargs=(instance, absolute_relaxation_steps,
                                              absolute_backend, penalty_mode, clip_bounds, boundary_strength, overlap_penalty_multiplier))
                if use_processes else None)
    if executor is None:
        _initialize_sa_worker(instance, absolute_relaxation_steps, absolute_backend, penalty_mode, clip_bounds, boundary_strength, overlap_penalty_multiplier)
    next_report = progress_interval
    try:
        while completed_steps < iterations:
            if stop_callback is not None and stop_callback():
                break
            if time_limit is not None and time.monotonic() - started >= time_limit:
                break
            if temperature_control is not None:
                requested_temperature = temperature_control()
                if requested_temperature is not None:
                    if requested_temperature < 0:
                        raise ValueError("temperature control must not return a negative value")
                    temperature = float(requested_temperature)
            block_steps = min(cooperative_interval, iterations - completed_steps)
            if gpu_resident_blocks:
                results = _run_mlx_absolute_block(
                    population, decoder, block_steps, temperature, rng, mlx_compaction_bias,
                    force_acceptance, force_strength, rotation_probability, dispatch,
                    overlap_directed_probability, single_axis_probability,
                    snap_probability, swap_probability, selection_swap_probability,
                    compaction_probability,
                    large_move_probability, large_move_scale)
            elif using_mlx:
                local_bests = list(current_solutions)
                local_feasible = [_validated_feasible(instance, s) for s in current_solutions]
                for _ in range(block_steps):
                    proposals = [_neighbor(candidate, decoder, rng)
                                 for candidate in population]
                    proposal_solutions = decoder.decode_many(proposals)
                    for i, (proposal, proposal_solution) in enumerate(
                            zip(proposals, proposal_solutions)):
                        valid = _validated_feasible(instance, proposal_solution)
                        if valid is not None and (local_feasible[i] is None or valid.objective > local_feasible[i].objective):
                            local_feasible[i] = valid
                        delta = proposal_solution.objective - current_solutions[i].objective
                        if (delta >= 0 or rng.random()
                                < math.exp(delta / max(temperature, 1e-12))):
                            population[i], current_solutions[i] = proposal, proposal_solution
                        if proposal_solution.objective > local_bests[i].objective:
                            local_bests[i] = proposal_solution
                results = list(zip(population, current_solutions, local_bests, local_feasible))
            else:
                tasks = [(candidate, block_steps, temperature, rng.getrandbits(64))
                         for candidate in population]
                results = (list(executor.map(_run_sa_block, tasks)) if executor is not None
                           else [_run_sa_block(task) for task in tasks])
            for i, (candidate, solution, block_best, block_feasible) in enumerate(results):
                if block_feasible is not None and block_feasible.objective > best_feasible.objective:
                    best_feasible = block_feasible
                population[i], current_solutions[i] = candidate, solution
                if block_best.objective > best.objective:
                    best = block_best
            recovery_source = max((entry[2] for entry in results), key=lambda value: value.objective)
            recovered = _recover_feasible_packing(instance, recovery_source)
            if recovered is not None and recovered.objective > best_feasible.objective:
                best_feasible = recovered
            completed_steps += block_steps

            # Cooperation is intentionally concentrated at the synchronization
            # boundary, so decentralized workers never communicate mid-block.
            pre_cooperation_population = list(population)
            pre_cooperation_solutions = list(current_solutions)
            cooperative_moves = []
            for i in range(population_size):
                if rng.random() >= cotrans_probability:
                    continue
                peer_index = rng.randrange(population_size - 1)
                if peer_index >= i:
                    peer_index += 1
                peer_served = set(pre_cooperation_solutions[peer_index].served)
                nxt = _cooperative_neighbor(population[i],
                                            pre_cooperation_population[peer_index],
                                            peer_served, decoder, rng)
                cooperative_moves.append((i, nxt))
            cooperative_solutions = decoder.decode_many(
                [candidate for _, candidate in cooperative_moves])
            for (i, nxt), nxt_s in zip(cooperative_moves, cooperative_solutions):
                valid = _validated_feasible(instance, nxt_s)
                if valid is not None and valid.objective > best_feasible.objective:
                    best_feasible = valid
                delta = nxt_s.objective - current_solutions[i].objective
                if delta >= 0 or rng.random() < math.exp(delta / max(temperature, 1e-12)):
                    population[i], current_solutions[i] = nxt, nxt_s
                if nxt_s.objective > best.objective:
                    best = nxt_s

            mean_objective = sum(s.objective for s in current_solutions) / population_size
            if mean_objective < previous_round_mean:
                temperature *= cooling_rate
            previous_round_mean = mean_objective
            if (progress_callback and progress_interval > 0
                    and completed_steps >= next_report):
                progress_callback(snapshot(max(current_solutions, key=lambda s: s.objective), completed_steps))
                while next_report <= completed_steps:
                    next_report += progress_interval
    finally:
        if executor is not None:
            executor.shutdown()
    return snapshot(best_feasible, completed_steps)


def tabu_search(instance: dict, iterations: int = 2_000, neighborhood_size: int = 50,
                tenure: int = 20, seed: Optional[int] = None,
                time_limit: Optional[float] = None,
                progress_callback: ProgressCallback = None,
                progress_interval: int = 1_000,
                stop_callback: StopCallback = None, allow_rotations=None) -> Solution:
    """Solve with tabu search; aspiration allows any new global best."""
    instance = rotation_policy(instance, allow_rotations)
    rng, decoder = random.Random(seed), Decoder(instance)
    current = _best_initial(decoder, rng)
    current_s = decoder.decode(current)
    best = max((current_s, decoder.decode(_empty_candidate(decoder))),
               key=lambda s: s.objective)
    if progress_callback:
        progress_callback(replace(current_s, search_steps=0))
    tabu: Dict[Candidate, int] = {}
    started = time.monotonic()
    evaluations = 0
    next_report = progress_interval
    completed_steps = 0
    for iteration in range(iterations):
        if stop_callback is not None and stop_callback():
            break
        if time_limit is not None and time.monotonic() - started >= time_limit:
            break
        completed_steps = iteration + 1
        candidates = {_neighbor(current, decoder, rng) for _ in range(neighborhood_size)}
        evaluations += len(candidates)
        admissible = [(decoder.decode(c), c) for c in candidates
                      if tabu.get(c, -1) <= iteration or decoder.decode(c).objective > best.objective]
        if not admissible:
            continue
        current_s, current = max(admissible, key=lambda pair: pair[0].objective)
        tabu[current] = iteration + tenure + rng.randrange(max(1, tenure // 3 + 1))
        if current_s.objective > best.objective:
            best = current_s
        if iteration % 100 == 0:
            tabu = {c: expiry for c, expiry in tabu.items() if expiry > iteration}
        if progress_callback and progress_interval > 0 and evaluations >= next_report:
            progress_callback(replace(current_s, search_steps=completed_steps))
            while next_report <= evaluations:
                next_report += progress_interval
    return replace(best, search_steps=completed_steps)


def genetic_algorithm(instance: dict, population_size: int = 80, generations: int = 300,
                      elite_fraction: float = .1, mutation_rate: float = .2,
                      tournament_size: int = 3, seed: Optional[int] = None,
                      time_limit: Optional[float] = None,
                      progress_callback: ProgressCallback = None,
                      progress_interval: int = 1_000,
                      selection_mutation_rate: float = .08,
                      immigrant_fraction: float = .05,
                      stop_callback: StopCallback = None,
                      capture_population: bool = False, allow_rotations=None) -> Solution:
    """Solve with a steady generational GA using assignment and order crossover."""
    instance = rotation_policy(instance, allow_rotations)
    if population_size < 4:
        raise ValueError("population_size must be at least 4")
    if not 0 <= selection_mutation_rate <= 1:
        raise ValueError("selection_mutation_rate must be between 0 and 1")
    if not 0 <= immigrant_fraction < 1:
        raise ValueError("immigrant_fraction must be between 0 and 1")
    rng, decoder = random.Random(seed), Decoder(instance)
    population = [_empty_candidate(decoder)]
    population.extend(_initial_candidate(decoder, rng) for _ in range(population_size - 1))
    started = time.monotonic()
    evaluations = 0
    next_report = progress_interval

    def select(scored):
        return max(rng.sample(scored, min(tournament_size, len(scored))),
                   key=lambda pair: pair[0])[1]

    def crossover(a: Candidate, b: Candidate) -> Candidate:
        n = len(a.order)
        # Transfer a complete vehicle load from b into a. The transferred load
        # remains packable, other a-loads only lose items, and displaced items
        # become unserved. This safely recombines partitions and selection.
        assignment = list(a.assignment)
        vehicle = rng.randint(1, decoder.m)
        incoming = {i for i, k in enumerate(b.assignment) if k == vehicle}
        for i, k in enumerate(assignment):
            if k == vehicle and i not in incoming:
                assignment[i] = 0
        for i in incoming:
            assignment[i] = vehicle
        left, right = sorted(rng.sample(range(n + 1), 2))
        segment = a.order[left:right]
        remaining = [x for x in b.order if x not in set(segment)]
        order = tuple(remaining[:left] + list(segment) + remaining[left:])
        genomes = list(a.packing_genome)
        if genomes and b.packing_genome:
            genomes[vehicle - 1] = b.packing_genome[vehicle - 1]
        return Candidate(tuple(assignment), order, tuple(genomes))

    def mutate_selection(candidate: Candidate) -> Candidate:
        assignment = list(candidate.assignment)
        i = rng.randrange(len(assignment))
        assignment[i] = 0 if assignment[i] else rng.randint(1, decoder.m)
        return Candidate(tuple(assignment), candidate.order, candidate.packing_genome)

    def progress_snapshot(solution: Solution, candidates: List[Candidate], step: int) -> Solution:
        served_counts = [len(decoder.decode(candidate).served) for candidate in candidates]
        return replace(solution, search_steps=step, population_unique=len(set(candidates)),
                       population_members=tuple(decoder.decode(c) for c in candidates) if capture_population else (),
                       population_served_range=(min(served_counts), max(served_counts)))

    initial_solutions = [decoder.decode(candidate) for candidate in population]
    best = max(initial_solutions, key=lambda solution: solution.objective)
    if progress_callback:
        progress_callback(progress_snapshot(best, population, 0))
    completed_steps = 0
    for generation in range(generations):
        if stop_callback is not None and stop_callback():
            break
        if time_limit is not None and time.monotonic() - started >= time_limit:
            break
        scored = sorted(((decoder.decode(c).objective, c) for c in population), reverse=True,
                        key=lambda pair: pair[0])
        evaluations += len(population)
        if scored[0][0] > best.objective:
            best = decoder.decode(scored[0][1])
        elite_count = max(1, int(population_size * elite_fraction))
        new_population = [c for _, c in scored[:elite_count]]
        immigrant_count = min(population_size - elite_count,
                              int(round(population_size * immigrant_fraction)))
        offspring_target = population_size - immigrant_count
        while len(new_population) < offspring_target:
            child = crossover(select(scored), select(scored))
            if rng.random() < mutation_rate:
                child = _neighbor(child, decoder, rng)
            if rng.random() < selection_mutation_rate:
                child = mutate_selection(child)
            new_population.append(child)
        while len(new_population) < population_size:
            immigrant = _initial_candidate(decoder, rng)
            # Immigrants deliberately span partial-selection solutions.
            for _ in range(rng.randint(1, max(1, len(immigrant.assignment) // 5))):
                immigrant = mutate_selection(immigrant)
            new_population.append(immigrant)
        population = new_population
        completed_steps = generation + 1
        if progress_callback and progress_interval > 0 and evaluations >= next_report:
            current_generation_best = max((decoder.decode(candidate) for candidate in population),
                                          key=lambda solution: solution.objective)
            if current_generation_best.objective > best.objective:
                best = current_generation_best
            progress_callback(progress_snapshot(current_generation_best, population,
                                                completed_steps))
            while next_report <= evaluations:
                next_report += progress_interval
    final = max((decoder.decode(c) for c in population), key=lambda s: s.objective)
    if final.objective > best.objective:
        best = final
    return progress_snapshot(best, population, completed_steps)


def validate_solution(instance: dict, solution: Solution) -> None:
    """Raise ValueError if a heuristic solution violates routing or packing."""
    seen = set()
    for k, route in solution.routes.items():
        if len(route) > 1 and (route[0] != 0 or route[-1] != 0):
            raise ValueError(f"route {k} is not depot-to-depot")
        customers = route[1:-1] if len(route) > 1 else []
        if seen.intersection(customers):
            raise ValueError("a customer is served by multiple vehicles")
        seen.update(customers)
        C, placed = instance["vehicles"][k], solution.packing[k]
        if set(customers) != {p.customer for p in placed}:
            raise ValueError(f"route/packing mismatch on vehicle {k}")
        for p in placed:
            if tuple(p.dims) not in _orientations(instance["items"][p.customer], instance.get("allow_rotations", True)):
                raise ValueError(f"illegal orientation for item {p.customer}")
            if any(p.position[a] < 0 or p.position[a] + p.dims[a] > C[a] for a in range(3)):
                raise ValueError(f"item {p.customer} is outside vehicle {k}")
        capacity = instance.get("weight_capacity")
        if capacity is not None:
            load = sum(instance.get("weights", {}).get(p.customer, 0.0) for p in placed)
            if load > capacity + 1e-9:
                raise ValueError(f"weight capacity exceeded on vehicle {k}")
        for i, p in enumerate(placed):
            if any(Decoder._overlaps(p.position, p.dims, q) for q in placed[i + 1:]):
                raise ValueError(f"overlap in vehicle {k}")
    expected_cost = (sum(instance["costs"][(a, b)] for route in solution.routes.values()
                        for a, b in zip(route, route[1:])) if float(instance.get("gamma", 1.0)) != 0 else 0.0)
    expected_revenue = sum(instance["revenues"][i] for i in seen)
    if not math.isclose(solution.objective, expected_revenue - expected_cost):
        raise ValueError("objective is inconsistent")
