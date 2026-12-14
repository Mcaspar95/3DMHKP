"""Experimental persistent elite search with geometry-preserving local repair.

The original IntegratedSearch remains the unchanged control. This version adds
stagnation-based restarts, elite replacement, and bounded partial packing repair.
"""
from rotation_policy import rotation_policy
from native_heuristics import BACKEND as _FAST_GEOMETRY
import math
import time
from dataclasses import replace

from constructive_heuristics import run_heuristic
from integrated_search import IntegratedSearch, SearchState, validate_incumbent
from metaheuristics import Placement, _orientations
from vlsi_sa import FloorplanDecoder


class LiveTemperature:
    """Manual changes rescale the automatic schedule; cooling continues."""
    def __init__(self):
        self.factor = 1.
        self.current = None

    def value(self, automatic, control=None):
        requested = control() if control is not None else None
        if requested is not None:
            if not math.isfinite(requested) or requested < 0:
                raise ValueError('temperature must be finite and nonnegative')
            self.factor = requested / max(automatic, 1e-12)
        self.current = automatic * self.factor
        return self.current


class PersistentSearch(IntegratedSearch):
    def __init__(self, instance, seed=42, warm_start=None, local_repair=True,
                 repair_backend='native', cooling_horizon=None, allow_rotations=None):
        instance = rotation_policy(instance, allow_rotations)
        if cooling_horizon is not None and (not math.isfinite(cooling_horizon) or cooling_horizon <= 0):
            raise ValueError('cooling_horizon must be finite and positive')
        if repair_backend not in ('native', 'mlx'):
            raise ValueError("repair_backend must be 'native' or 'mlx'")
        super().__init__(instance, seed, warm_start)
        self.repair_backend = repair_backend
        self.cooling_horizon = cooling_horizon
        self.live_temperature = LiveTemperature()
        self.mlx_insertion = None
        if repair_backend == 'mlx':
            from mlx_persistent import MLXInsertion
            self.mlx_insertion = MLXInsertion()
        self.local_repair_enabled = local_repair
        self.stats['local_repair'] = dict(attempts=0, accepted=0, improvements=0)
        for stat in self.stats.values():
            stat.update(seconds=0., gain=0., noops=0)
        self.restart_count = 0
        self.restart_seconds = 0.
        self.best_state = self.current
        self.last_progress = 0.
        self.last_restart = 0.
        self.orientations = {i: _orientations(instance['items'][i], instance.get('allow_rotations', True)) for i in self.customers}

    @staticmethod
    def signature(state):
        return tuple((v, tuple(sorted(p.customer for p in boxes)))
                     for v, boxes in sorted(state.solution.packing.items()))

    def _record(self, state, started, callback):
        improved = state.solution.objective > self.best.objective
        signature = self.signature(state)
        matches = [j for j, previous in enumerate(self.elite) if self.signature(previous) == signature]
        if matches and state.solution.objective > self.elite[matches[0]].solution.objective:
            self.elite[matches[0]] = state
        super()._record(state, started, callback)
        self.elite.sort(key=lambda s: s.solution.objective, reverse=True)
        if improved:
            self.best_state = state
            self.last_progress = self.elapsed + time.monotonic()-started

    def _insert(self, customer, vehicle, packing, deadline):
        """Try all legal orientations at face corners, preserving every old box."""
        capacity = self.instance.get('weight_capacity')
        weights = self.instance.get('weights', {})
        if capacity is not None and sum(weights.get(p.customer, 0) for p in packing)+weights.get(customer, 0) > capacity+1e-9:
            return None
        container = self.instance['vehicles'][vehicle]
        points = sorted(FloorplanDecoder.points(packing))
        if self.mlx_insertion is not None:
            if self.mlx_insertion.supported(container, self.orientations[customer], packing):
                result = self.mlx_insertion.best(points, self.orientations[customer], packing,
                                                 container, deadline)
                return None if result is None else Placement(customer, *result)
            self.mlx_insertion.stats['unsupported'] += 1
        if (_FAST_GEOMETRY is not None
                and _FAST_GEOMETRY.supported(packing, [container, *self.orientations[customer]])):
            result = _FAST_GEOMETRY.insert(packing, points, self.orientations[customer], container, deadline)
            return None if result is None else Placement(customer, *result)
        ext = tuple(max((p.position[a]+p.dims[a] for p in packing), default=0) for a in range(3))
        obstacles = [(p.position, tuple(p.position[a]+p.dims[a] for a in range(3))) for p in packing]
        best = None
        for dims in self.orientations[customer]:
            for index, pos in enumerate(points):
                if index % 32 == 0 and time.monotonic() >= deadline:
                    return None if best is None else best[1]
                ends = tuple(pos[a]+dims[a] for a in range(3))
                if any(ends[a] > container[a] for a in range(3)):
                    continue
                if any(pos[0] < end[0] and start[0] < ends[0]
                       and pos[1] < end[1] and start[1] < ends[1]
                       and pos[2] < end[2] and start[2] < ends[2]
                       for start, end in obstacles):
                    continue
                score = (math.prod(max(ext[a], ends[a]) for a in range(3)), pos[2], pos[1], pos[0], dims)
                if best is None or score < best[0]:
                    best = score, Placement(customer, pos, dims)
        return None if best is None else best[1]

    def _repair(self, deadline, incoming=None, vehicle=None, diagnostics=None,
                restore_on_timeout=False):
        old = self.current
        rng = self.rng
        outsiders = [i for i in (self.customers if incoming is None else incoming)
                     if i not in old.solution.served]
        if not outsiders:
            return old
        v = rng.choice(self.vehicles) if vehicle is None else vehicle
        boxes = old.solution.packing[v]
        if boxes:
            pivot = min(rng.sample(boxes, min(4, len(boxes))),
                        key=lambda p: self.revenues[p.customer]/self.volumes[p.customer])
            near = sorted(boxes, key=lambda p: sum((p.position[a]-pivot.position[a])**2 for a in range(3)))
            victims = near[:rng.randint(1, min(4, len(near)))]
        else:
            victims = []
        removed = {p.customer for p in victims}
        placed = [p for p in boxes if p.customer not in removed]
        exponent = rng.uniform(.4, 1.)
        incoming = sorted(rng.sample(outsiders, min(20, len(outsiders))), key=lambda i:
                          -(self.revenues[i]-self._insertion(i, old.solution.routes[v])) / self.volumes[i]**exponent)[:6]
        # Incoming boxes get first use of the exposed cavity; victims may refill.
        self._refill(incoming + [p.customer for p in victims], v, placed, deadline)
        refill_deadline_reached = time.monotonic() >= deadline
        packing = dict(old.solution.packing)
        packing[v] = placed
        solution = self._solution(packing, old.solution, {v})
        delta = solution.objective-old.solution.objective
        fallback = restore_on_timeout and refill_deadline_reached and delta < 0
        if diagnostics is not None:
            served = {p.customer for p in placed}
            diagnostics.update(deadline_reached=refill_deadline_reached,
                               removed=len(victims),
                               missing_victims=len(removed-served),
                               inserted=len(served-{p.customer for p in boxes}),
                               raw_delta=delta, fallback=fallback)
        if fallback:
            # Roll back atomically: no extra packing work or geometry changes.
            return old
        # Unselected victim coordinates remain untouched in old; discarded
        # proposals cannot mutate the current solution or its pools.
        pools = {k: list(ids) for k, ids in old.pools.items()}
        added = {p.customer for p in placed} - {p.customer for p in boxes}
        for k in pools:
            pools[k] = [i for i in pools[k] if i not in added]
        pools[v] = [p.customer for p in placed] + [i for i in pools[v] if i not in {p.customer for p in placed}]
        return SearchState(pools, dict(old.axes), solution)

    def _refill(self, pending, vehicle, placed, deadline):
        """Ordered insertion; MLX evaluates the pending customers together."""
        container = self.instance['vehicles'][vehicle]
        orientations = [d for i in pending for d in self.orientations[i]]
        if (self.mlx_insertion is None or not pending
                or not self.mlx_insertion.supported(container, orientations, placed)):
            for i in pending:
                if time.monotonic() >= deadline:
                    break
                box = self._insert(i, vehicle, placed, deadline)
                if box is not None:
                    placed.append(box)
            return
        weights = self.instance.get('weights', {})
        capacity = self.instance.get('weight_capacity')
        while pending and time.monotonic() < deadline:
            load = sum(weights.get(p.customer, 0) for p in placed)
            choices = [(i, self.orientations[i]) for i in pending
                       if capacity is None or load+weights.get(i, 0) <= capacity+1e-9]
            if not choices:
                break
            result = self.mlx_insertion.best_many(sorted(FloorplanDecoder.points(placed)),
                                                  choices, placed, container, deadline)
            if result is None:
                break
            customer, position, dims = result
            placed.append(Placement(customer, position, dims))
            pending = pending[pending.index(customer)+1:]

    def _ordinary(self, name, pools, axes, affected, deadline, stopped):
        packing = dict(self.current.solution.packing)
        for v in sorted(affected):
            if stopped(): return None
            if name == 'shape_swap':
                removed = set(self.current.pools[v])-set(pools[v])
                added = set(pools[v])-set(self.current.pools[v])
                a, b = next(iter(removed)), next(iter(added))
                packing[v] = [replace(p, customer=b) if p.customer == a else p for p in packing[v]]
            else:
                packing[v] = self._pack(v, pools[v], axes[v])
            if len(self.vehicles) > 1 and name in ('relocate', 'exchange', 'ruin'):
                deeper = self.decoder._solve_knapsack(pools[v], self.instance['vehicles'][v],
                    deadline=min(deadline, time.monotonic()+.02))
                packing[v] = max([packing[v], deeper], key=lambda boxes:
                    self._solution({**packing, v: boxes}, self.current.solution, {v}).objective)
        return SearchState(pools, axes, self._solution(packing, self.current.solution, affected))

    def advance(self, seconds=300, progress_callback=None, stop_callback=None,
                temperature_control=None):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('seconds must be finite and positive')
        started = time.monotonic()
        deadline = started+seconds-min(.05, seconds*.05)
        callback = progress_callback
        last_report = started
        def temperature():
            elapsed = time.monotonic()-started
            if self.cooling_horizon is not None:
                elapsed += self.elapsed
            automatic = max(1., abs(self.best.objective)*.002*
                            (1-min(1., elapsed/(self.cooling_horizon or seconds))))
            return self.live_temperature.value(automatic, temperature_control)
        def report(solution):
            nonlocal last_report
            last_report = time.monotonic()
            if callback:
                callback(replace(solution, temperature=temperature(), search_steps=self.steps,
                                 elapsed_seconds=self.elapsed+last_report-started))
        progress_callback = report if callback else None
        def stopped(): return time.monotonic() >= deadline or bool(stop_callback and stop_callback())
        if not self.initialized and self.customers:
            for name in ('Greedy revenue', 'Constructive knapsack', 'VLSI greedy profit', 'VLSI greedy density'):
                if stopped(): break
                state = self._state(run_heuristic(self.instance, name, self.seed))
                self._record(state, started, progress_callback)
            self.current = self.best_state
            self.initial_objective = self.best.objective
            self.initialized = True
        temperature()
        if callback:
            report(self.best)
        stagnation_seconds = 3.0
        local_spent = 0.
        while not stopped() and self.customers:
            if callback and time.monotonic()-last_report >= 1.:
                report(self.best)
            now = self.elapsed+time.monotonic()-started
            if now-max(self.last_progress, self.last_restart) >= stagnation_seconds:
                restart_started = time.monotonic()
                self.restart_count += 1
                # Preserve independent constructor exploration, but allow each
                # promising basin time to progress before replacing it.
                if self.restart_count % 3 == 0:
                    state = self._state(run_heuristic(self.instance, 'Constructive knapsack',
                                                       (self.seed or 0)+self.restart_count))
                    self._record(state, started, progress_callback)
                    self.current = state
                elif self.restart_count % 3 == 1:
                    self.current = self.best_state
                else:
                    self.current = self.rng.choice(self.elite)
                self.last_restart = self.elapsed+time.monotonic()-started
                self.restart_seconds += time.monotonic()-restart_started
                if stopped(): break
            proposal_started = time.monotonic()
            if (self.local_repair_enabled and local_spent < .25*(proposal_started-started)
                    and self.rng.random() < .15):
                name = 'local_repair'
                proposal = self._repair(min(deadline, proposal_started+.08))
                local_spent += time.monotonic()-proposal_started
            else:
                name, pools, axes, affected = self._proposal()
                proposal = self._ordinary(name, pools, axes, affected, deadline, stopped)
            stat = self.stats[name]
            stat['seconds'] += time.monotonic()-proposal_started
            if proposal is None or stopped(): break
            self.steps += 1
            stat['attempts'] += 1
            if proposal.solution.packing == self.current.solution.packing and proposal.solution.routes == self.current.solution.routes:
                stat['noops'] += 1
            delta = proposal.solution.objective-self.current.solution.objective
            gain = max(0., proposal.solution.objective-self.best.objective)
            current_temperature = temperature()
            if delta >= 0 or self.rng.random() < math.exp(max(-700, delta/max(current_temperature, 1e-12))):
                self.current = proposal
                stat['accepted'] += 1
            if gain:
                stat['improvements'] += 1
                stat['gain'] += gain
            self._record(proposal, started, progress_callback)
        validate_incumbent(self.instance, self.best)
        self.elapsed += time.monotonic()-started
        return replace(self.best, search_steps=self.steps, elapsed_seconds=self.elapsed,
                       temperature=self.live_temperature.current)


def persistent_search(instance, time_limit=300, seed=42, warm_start=None,
                      progress_callback=None, stop_callback=None, repair_backend='native',
                      cooling_horizon=None, temperature_control=None, allow_rotations=None):
    instance = rotation_policy(instance, allow_rotations)
    started = time.monotonic()
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be finite and positive')
    session = PersistentSearch(instance, seed=seed, warm_start=warm_start,
                               repair_backend=repair_backend, cooling_horizon=cooling_horizon)
    remaining = time_limit-(time.monotonic()-started)
    result = session.best if remaining <= 0 else session.advance(
        remaining, progress_callback, stop_callback, temperature_control)
    return replace(result, elapsed_seconds=time.monotonic()-started)
