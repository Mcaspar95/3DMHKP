"""Sequential cooperative Persistent Search under a single elapsed-time budget."""
from rotation_policy import rotation_policy
import math
import random
import time
from statistics import median
from dataclasses import replace

from constructive_heuristics import run_heuristic
from integrated_search import validate_incumbent
from persistent_search import LiveTemperature, PersistentSearch


class PopulationPersistentSearch:
    def __init__(self, instance, seed=42, warm_start=None, population_size=4,
                 cotrans_probability=1., cooperation_share=.25,
                 repair_backend='native', capture_population=False,
                 repair_timeout_fallback=False, cooperation_temperature='fitness',
                 cooperation_min_slice=.001, cooling_horizon=None, allow_rotations=None):
        instance = rotation_policy(instance, allow_rotations)
        if cooling_horizon is not None and (not math.isfinite(cooling_horizon) or cooling_horizon <= 0):
            raise ValueError('cooling_horizon must be finite and positive')
        if not isinstance(population_size, int) or population_size < 2:
            raise ValueError('population_size must be an integer of at least two')
        if not 0 <= cotrans_probability <= 1:
            raise ValueError('cotrans_probability must be in [0, 1]')
        if not 0 <= cooperation_share < 1:
            raise ValueError('cooperation_share must be in [0, 1)')
        if cooperation_temperature not in ('fitness', 'loss'):
            raise ValueError('cooperation_temperature must be fitness or loss')
        if not .001 <= cooperation_min_slice <= .02:
            raise ValueError('cooperation_min_slice must be between .001 and .02 seconds')
        self.instance = instance
        self.rng = random.Random(seed)
        self.members = [PersistentSearch(instance, seed=self.rng.randrange(2**31),
                         warm_start=warm_start, repair_backend=repair_backend)
                        for _ in range(population_size)]
        self.cotrans_probability = cotrans_probability
        self.cooperation_share = cooperation_share
        self.capture_population = capture_population
        self.repair_timeout_fallback = repair_timeout_fallback
        self.cooperation_temperature = cooperation_temperature
        self.cooperation_min_slice = cooperation_min_slice
        self.cooperation_loss_samples = []
        self.cooperation_calibrated_temperature = None
        self.best = self.members[0].best
        self.archive = []
        self.elapsed = 0.
        self.cooling_horizon = cooling_horizon
        self.live_temperature = LiveTemperature()
        self.local_seconds = self.cooperation_seconds = 0.
        self.local_repair_seconds = [0.] * population_size
        self.member_local_seconds = [0.] * population_size
        self.initialized = 0
        self.rounds = self.steps = 0
        self.initial_objective = self.best.objective
        self.history = []
        self.stats = {'cooperation': dict(opportunities=0, selected=0, budget_skips=0,
                          no_donor=0, attempts=0, accepted=0, improvements=0,
                          global_improvements=0, noops=0, gain=0., seconds=0.,
                          repair_diagnostics=dict(proposals=0, deadline_reached=0,
                              negative=0, negative_at_deadline=0, loss_sum=0.,
                              loss_at_deadline_sum=0., loss_over_temperature_sum=0.,
                              downhill_accept_probability_sum=0.,
                              removed=0, missing_victims=0, inserted=0,
                              fallbacks=0, positive=0, zero=0))}

    @staticmethod
    def signature(state):
        # Keep different feasible geometries/routes even for the same partition.
        return tuple((v, tuple(sorted((p.customer, p.position, p.dims) for p in boxes)),
                      tuple(state.solution.routes[v]))
                     for v, boxes in sorted(state.solution.packing.items()))

    def snapshot(self, elapsed=None):
        solutions = [m.current.solution for m in self.members]
        return replace(self.best, search_steps=self.steps,
                       temperature=self.live_temperature.current,
                       elapsed_seconds=self.elapsed if elapsed is None else elapsed,
                       population_size=len(solutions),
                       population_members=tuple(solutions) if self.capture_population else (),
                       population_unique=len({self.signature(m.current) for m in self.members}),
                       population_average_objective=sum(s.objective for s in solutions)/len(solutions),
                       population_served_range=(min(len(s.served) for s in solutions),
                                                max(len(s.served) for s in solutions)))

    def _record(self, state, started, callback):
        improved = state.solution.objective > self.best.objective
        eligible = len(self.archive) < 16 or state.solution.objective > self.archive[-1].solution.objective
        signature = self.signature(state) if improved or eligible else None
        if improved or eligible and all(signature != self.signature(s) for s in self.archive):
            validate_incumbent(self.instance, state.solution)
            if all(signature != self.signature(s) for s in self.archive):
                self.archive.append(state)
                self.archive.sort(key=lambda s: s.solution.objective, reverse=True)
                del self.archive[16:]
        if improved:
            self.best = state.solution
            elapsed = self.elapsed + time.monotonic()-started
            self.history.append(dict(seconds=elapsed, objective=self.best.objective))
            if callback:
                callback(self.snapshot(elapsed))

    def _accept(self, member, proposal, temperature, started, stat):
        """Commit only complete proposals; never mutate an existing donor state."""
        stat['attempts'] += 1
        if (proposal.solution.packing == member.current.solution.packing
                and proposal.solution.routes == member.current.solution.routes):
            stat['noops'] += 1
        delta = proposal.solution.objective-member.current.solution.objective
        gain = max(0., proposal.solution.objective-member.best.objective)
        if delta >= 0 or member.rng.random() < math.exp(max(-700., delta/max(temperature, 1e-12))):
            member.current = proposal
            stat['accepted'] += 1
        if gain:
            stat['improvements'] += 1
            stat['gain'] += gain
        member.steps += 1
        self.steps += 1
        member._record(proposal, started, None)

    def _local_step(self, index, deadline, temperature, stopped):
        member = self.members[index]
        started = time.monotonic()
        try:
            if member.elapsed-max(member.last_progress, member.last_restart) >= 3.:
                member.restart_count += 1
                if member.restart_count % 3 == 0:
                    state = member._state(run_heuristic(self.instance, 'Constructive knapsack',
                                          member.seed+member.restart_count, deadline=deadline))
                    if stopped():
                        return None
                    member._record(state, started, None)
                    member.current = state
                elif member.restart_count % 3 == 1:
                    member.current = member.best_state
                else:
                    # Local archives keep p=0 members independent.
                    member.current = member.rng.choice(member.elite)
                member.last_restart = member.elapsed+time.monotonic()-started
                member.restart_seconds += time.monotonic()-started
                return member.current
            proposal_started = time.monotonic()
            repair = (self.local_repair_seconds[index] < .25*self.member_local_seconds[index]
                      and member.rng.random() < .15)
            if repair:
                name = 'local_repair'
                proposal = member._repair(min(deadline, proposal_started+.08))
            else:
                name, pools, axes, affected = member._proposal()
                proposal = member._ordinary(name, pools, axes, affected, deadline, stopped)
            spent = time.monotonic()-proposal_started
            if repair:
                self.local_repair_seconds[index] += spent
            stat = member.stats[name]
            stat['seconds'] += spent
            if proposal is None or stopped():
                return None
            self._accept(member, proposal, temperature, started, stat)
            return proposal
        finally:
            spent = time.monotonic()-started
            member.elapsed += spent
            self.local_seconds += spent
            self.member_local_seconds[index] += spent

    def _cooperate(self, index, donor, deadline, temperature, stopped):
        member = self.members[index]
        incoming = [i for i in donor.solution.served if i not in member.current.solution.served]
        stat = self.stats['cooperation']
        if not incoming:
            stat['no_donor'] += 1
            return None
        started = time.monotonic()
        try:
            # Donor supplies successful customer choices; exact recipient geometry
            # and route-aware ranking decide which can profitably enter its cavity.
            pivot = member.rng.choice(incoming)
            vehicle = min(member.vehicles, key=lambda v:
                          member._insertion(pivot, member.current.solution.routes[v]))
            detail = {}
            proposal = member._repair(deadline, incoming=incoming, vehicle=vehicle,
                                      diagnostics=detail,
                                      restore_on_timeout=self.repair_timeout_fallback)
            if stopped():
                return None
            diagnostic = stat['repair_diagnostics']
            diagnostic['proposals'] += 1
            for key in ('deadline_reached', 'removed', 'missing_victims', 'inserted'):
                diagnostic[key] += detail[key]
            delta = detail['raw_delta']
            # Temperature for this proposal was chosen from prior observations.
            # Freeze after the pilot sample; never adapt to the current loss.
            self._observe_cooperation_loss(delta)
            diagnostic['positive'] += delta > 0
            diagnostic['zero'] += delta == 0
            if delta < 0:
                diagnostic['negative'] += 1
                diagnostic['negative_at_deadline'] += detail['deadline_reached']
                diagnostic['loss_sum'] -= delta
                diagnostic['loss_at_deadline_sum'] -= delta * detail['deadline_reached']
                diagnostic['loss_over_temperature_sum'] -= delta/max(temperature, 1e-12)
                diagnostic['downhill_accept_probability_sum'] += math.exp(max(-700., delta/max(temperature, 1e-12)))
            if detail['fallback']:
                diagnostic['fallbacks'] += 1
                # Count attempted work, but never label rollback an accepted move.
                stat['attempts'] += 1
                member.steps += 1
                self.steps += 1
                return None
            if proposal.solution.objective > self.best.objective:
                stat['global_improvements'] += 1
            self._accept(member, proposal, temperature, started, stat)
            return proposal
        finally:
            spent = time.monotonic()-started
            member.elapsed += spent
            self.cooperation_seconds += spent
            stat['seconds'] += spent

    def _observe_cooperation_loss(self, delta):
        if delta < 0 and len(self.cooperation_loss_samples) < 128:
            self.cooperation_loss_samples.append(-delta)
            if len(self.cooperation_loss_samples) == 128:
                self.cooperation_calibrated_temperature = -median(self.cooperation_loss_samples)/math.log(.2)

    def _temperature(self, member, progress, cooperative=False):
        base = abs(member.best.objective)*.002
        if (cooperative and self.cooperation_temperature == 'loss'
                and self.cooperation_calibrated_temperature is not None):
            base = self.cooperation_calibrated_temperature
        return max(1., base*(1-min(1., max(0., progress))))

    def advance(self, seconds=300, progress_callback=None, stop_callback=None,
                temperature_control=None):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('seconds must be finite and positive')
        started = time.monotonic()
        deadline = started+seconds-min(.05, seconds*.05)
        if self.cooling_horizon is None:
            self.cooling_horizon = self.elapsed+seconds
        def stopped():
            return time.monotonic() >= deadline or bool(stop_callback and stop_callback())
        def temperature(member, cooperative=False):
            progress = min(1., (self.elapsed+time.monotonic()-started)/self.cooling_horizon)
            return self.live_temperature.value(
                self._temperature(member, progress, cooperative), temperature_control)
        callback = progress_callback
        last_report = started
        def report(solution):
            nonlocal last_report
            last_report = time.monotonic()
            if callback:
                callback(solution)
        progress_callback = report if callback else None
        constructors = ('Greedy revenue', 'Constructive knapsack',
                        'VLSI greedy profit', 'VLSI greedy density')
        try:
            while self.initialized < len(self.members) and self.members[0].customers and not stopped():
                member = self.members[self.initialized]
                state = member._state(run_heuristic(self.instance,
                                      constructors[self.initialized % len(constructors)], member.seed, deadline=deadline))
                # Commit completed feasible work even if this slice expired during
                # construction; otherwise every revisit repeats the same member.
                member._record(state, time.monotonic(), None)
                member.current = member.best_state
                member.initialized = True
                member.initial_objective = member.best.objective
                self.initialized += 1
                temperature(member)
                self._record(member.current, started, progress_callback)
                self.initial_objective = self.best.objective
            temperature(self.members[0])
            if callback:
                report(self.snapshot(self.elapsed+time.monotonic()-started))
            while not stopped() and self.members[0].customers:
                order = [(self.rounds+i) % len(self.members) for i in range(len(self.members))]
                for index in order:
                    if stopped(): break
                    if callback and time.monotonic()-last_report >= 1.:
                        temperature(self.members[index])
                        report(self.snapshot(self.elapsed+time.monotonic()-started))
                    proposal = self._local_step(index, deadline, temperature(self.members[index]), stopped)
                    if proposal is not None:
                        self._record(proposal, started, progress_callback)
                donors = tuple(member.current for member in self.members)
                for index in order:
                    if stopped(): break
                    stat = self.stats['cooperation']
                    stat['opportunities'] += 1
                    if self.rng.random() >= self.cotrans_probability:
                        continue
                    stat['selected'] += 1
                    allowance = (self.cooperation_share/(1-self.cooperation_share)
                                 *self.local_seconds-self.cooperation_seconds)
                    # Accumulate enough credit for actual insertion work instead
                    # of repeatedly proposing cavities with an expired refill slice.
                    if allowance < self.cooperation_min_slice:
                        stat['budget_skips'] += 1
                        continue
                    # Uniform peers; disagreements are checked without altering them.
                    peer = self.rng.randrange(len(donors)-1)
                    if peer >= index: peer += 1
                    proposal = self._cooperate(index, donors[peer],
                        min(deadline, time.monotonic()+min(.02, allowance)),
                        temperature(self.members[index], cooperative=True), stopped)
                    if proposal is not None:
                        self._record(proposal, started, progress_callback)
                self.rounds += 1
            validate_incumbent(self.instance, self.best)
        finally:
            self.elapsed += time.monotonic()-started
        return self.snapshot()

    def diagnostics(self):
        solutions = [m.current.solution for m in self.members]
        return dict(rounds=self.rounds, steps=self.steps, cooperation=self.stats['cooperation'],
                    local_seconds=self.local_seconds, cooperation_seconds=self.cooperation_seconds,
                    population_best=max(s.objective for s in solutions),
                    population_average=sum(s.objective for s in solutions)/len(solutions),
                    member_active_seconds=[m.elapsed for m in self.members],
                    member_steps=[m.steps for m in self.members],
                    member_restarts=[m.restart_count for m in self.members],
                    repair_timeout_fallback=self.repair_timeout_fallback,
                    cooperation_temperature=self.cooperation_temperature,
                    cooling_horizon=self.cooling_horizon,
                    cooperation_min_slice=self.cooperation_min_slice,
                    cooperation_calibration=dict(sample_count=len(self.cooperation_loss_samples),
                        median_loss=median(self.cooperation_loss_samples) if self.cooperation_loss_samples else None,
                        initial_temperature=self.cooperation_calibrated_temperature,
                        target_median_acceptance=.2),
                    member_operators=[m.stats for m in self.members])


def population_persistent_search(instance, time_limit=300, seed=42, warm_start=None,
                                 population_size=4, cotrans_probability=1.,
                                 cooperation_share=.25, repair_backend='native',
                                 capture_population=False, progress_callback=None,
                                 stop_callback=None, repair_timeout_fallback=False,
                                 cooperation_temperature='fitness', cooperation_min_slice=.001,
                                 cooling_horizon=None, temperature_control=None, allow_rotations=None):
    instance = rotation_policy(instance, allow_rotations)
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be finite and positive')
    started = time.monotonic()
    session = PopulationPersistentSearch(instance, seed, warm_start, population_size,
        cotrans_probability, cooperation_share, repair_backend, capture_population,
        repair_timeout_fallback, cooperation_temperature, cooperation_min_slice,
        cooling_horizon)
    remaining = time_limit-(time.monotonic()-started)
    result = session.snapshot() if remaining <= 0 else session.advance(
        remaining, progress_callback, stop_callback, temperature_control)
    return replace(result, elapsed_seconds=time.monotonic()-started)
