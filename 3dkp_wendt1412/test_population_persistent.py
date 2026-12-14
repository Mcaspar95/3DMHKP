import copy
import math
import time
import unittest
from unittest.mock import patch

from integrated_search import validate_incumbent
from metaheuristics import Placement
from population_persistent import PopulationPersistentSearch, population_persistent_search
from persistent_search import PersistentSearch
from test_vlsi_sa import instance


class PopulationPersistentTests(unittest.TestCase):
    def test_constructor_timeout_preserves_progress_and_resumes_local_search(self):
        data = instance({1: (2, 2, 1)}, {1: 10}, container=(3, 3, 1))
        session = PopulationPersistentSearch(data, population_size=2)
        feasible = session.members[0]._solution({1: [Placement(1, (0, 0, 0), (2, 2, 1))]})
        clock, calls = [0.], []
        def constructor(instance, name, seed, *, deadline):
            calls.append((name, deadline))
            if name == 'Constructive knapsack':
                clock[0] += .2
            return feasible
        def local(index, deadline, temperature, stopped):
            clock[0] += .1
            return None
        with patch('population_persistent.time.monotonic', side_effect=lambda: clock[0]), \
             patch('population_persistent.run_heuristic', side_effect=constructor), \
             patch.object(session, '_local_step', side_effect=local) as step:
            session.advance(.1)
            self.assertEqual(session.initialized, 2)
            self.assertEqual([m.best.objective for m in session.members], [10, 10])
            self.assertEqual(len(calls), 2)
            self.assertAlmostEqual(calls[1][1], .095)
            session.advance(.1)
            self.assertEqual(len(calls), 2)
            self.assertTrue(step.called)
        validate_incumbent(data, session.best)

    def test_live_temperature_and_periodic_population_snapshots(self):
        data = instance({1: (1, 1, 1)}, {1: 50000})
        snapshots = []
        controls = iter([40])
        result = population_persistent_search(data, time_limit=1.15,
            population_size=2, capture_population=True,
            progress_callback=snapshots.append,
            temperature_control=lambda: next(controls, None))
        self.assertEqual(snapshots[0].search_steps, 0)
        self.assertEqual(snapshots[0].temperature, 40)
        self.assertTrue(all(s.temperature is not None for s in snapshots))
        self.assertTrue(any(s.elapsed_seconds >= 1 for s in snapshots))
        self.assertLess(result.temperature, 40)
        self.assertEqual(len(result.population_members), 2)

    def test_explicit_cooling_duration_survives_resume(self):
        data = instance({1: (1, 1, 1)}, {1: 50000})
        session = PopulationPersistentSearch(data, cooling_horizon=4500)
        session.advance(.02)
        session.advance(.02)
        self.assertEqual(session.cooling_horizon, 4500)
        self.assertEqual(session.diagnostics()['cooling_horizon'], 4500)
        member = session.members[0]
        self.assertGreater(session._temperature(member, 300/4500),
                           session._temperature(member, 300/300))
        for value in (0, -1, float('nan'), float('inf')):
            for constructor in (PopulationPersistentSearch, PersistentSearch):
                with self.subTest(value=value, constructor=constructor), self.assertRaises(ValueError):
                    constructor(data, cooling_horizon=value)

    def fixture(self):
        data = instance({1:(2,2,2), 2:(1,2,2), 3:(1,2,2), 4:(1,2,2)},
                        {1:5, 2:4, 3:4, 4:10}, container=(3,2,2))
        session = PopulationPersistentSearch(data, seed=1, population_size=2,
                                             capture_population=True)
        recipient, donor = session.members
        recipient.current = recipient._state(recipient._solution({1:[
            Placement(1,(0,0,0),(2,2,2)), Placement(4,(2,0,0),(1,2,2))]}))
        donor.current = donor._state(donor._solution({1:[
            Placement(2,(0,0,0),(1,2,2)), Placement(3,(1,0,0),(1,2,2))]}))
        return data, session

    def test_cooperation_uses_peer_and_preserves_retained_geometry(self):
        data, session = self.fixture()
        recipient, donor = session.members
        before = copy.deepcopy([m.current for m in session.members])
        with patch.object(recipient.rng, 'randint', return_value=1):
            result = session._cooperate(0, donor.current, time.monotonic()+1, 1, lambda:False)
        validate_incumbent(data, result.solution)
        self.assertEqual(result.solution.objective, 18)
        self.assertIn(before[0].solution.packing[1][1], result.solution.packing[1])
        self.assertEqual(donor.current, before[1])
        self.assertEqual(sorted(i for ids in result.pools.values() for i in ids), [1,2,3,4])
        self.assertEqual(session.stats['cooperation']['accepted'], 1)

    def test_stopped_cooperation_does_not_commit(self):
        _, session = self.fixture()
        before = copy.deepcopy([m.current for m in session.members])
        result = session._cooperate(0, session.members[1].current, time.monotonic()+1, 1, lambda:True)
        self.assertIsNone(result)
        self.assertEqual([m.current for m in session.members], before)

    def test_timeout_fallback_restores_exact_state_without_counting_acceptance(self):
        data, session = self.fixture()
        session.repair_timeout_fallback = True
        before = copy.deepcopy([m.current for m in session.members])
        with patch.object(session.members[0].rng, 'randint', return_value=1):
            result = session._cooperate(0, session.members[1].current,
                                       time.monotonic()-1, 1, lambda:False)
        self.assertIsNone(result)
        self.assertEqual([m.current for m in session.members], before)
        stat = session.stats['cooperation']
        self.assertEqual((stat['attempts'], stat['accepted'], stat['noops']), (1,0,0))
        detail = stat['repair_diagnostics']
        self.assertEqual((detail['deadline_reached'], detail['negative'],
                          detail['fallbacks'], detail['missing_victims']), (1,1,1,1))
        self.assertGreater(detail['loss_sum'], 0)
        self.assertEqual(session.steps, sum(m.steps for m in session.members))
        validate_incumbent(data, session.members[0].current.solution)

    def test_fallback_does_not_suppress_completed_downhill_proposal(self):
        data, session = self.fixture()
        member = session.members[0]
        detail = {}
        with patch.object(member, '_refill'), patch.object(member.rng, 'randint', return_value=1):
            proposal = member._repair(time.monotonic()+10, incoming=[2,3], vehicle=1,
                                      diagnostics=detail, restore_on_timeout=True)
        self.assertLess(detail['raw_delta'], 0)
        self.assertFalse(detail['deadline_reached'])
        self.assertFalse(detail['fallback'])
        self.assertLess(proposal.solution.objective, member.current.solution.objective)
        validate_incumbent(data, proposal.solution)

    def test_timeout_fallback_keeps_profitable_partial_repair(self):
        data, session = self.fixture()
        member = session.members[0]
        detail = {}
        def refill(pending, vehicle, placed, deadline):
            placed.extend([Placement(2,(0,0,0),(1,2,2)), Placement(3,(1,0,0),(1,2,2))])
        with patch.object(member, '_refill', side_effect=refill), \
             patch.object(member.rng, 'randint', return_value=1):
            proposal = member._repair(time.monotonic()-1, incoming=[2,3], vehicle=1,
                                      diagnostics=detail, restore_on_timeout=True)
        self.assertTrue(detail['deadline_reached'])
        self.assertFalse(detail['fallback'])
        self.assertEqual(detail['raw_delta'], 3)
        validate_incumbent(data, proposal.solution)

    def test_rejected_proposal_leaves_recipient_and_donor_intact(self):
        _, session = self.fixture()
        recipient, donor = session.members
        recipient.best = recipient.current.solution
        recipient.best_state = recipient.current
        before = copy.deepcopy([m.current for m in session.members])
        with patch.object(recipient.rng, 'random', return_value=.5):
            session._accept(recipient, donor.current, 1e-12, time.monotonic(),
                            session.stats['cooperation'])
        self.assertEqual([m.current for m in session.members], before)
        self.assertEqual(session.stats['cooperation']['accepted'], 0)

    def test_round_uses_frozen_donors(self):
        _, session = self.fixture()
        session.initialized = 2
        session.local_seconds = 10
        original = tuple(m.current for m in session.members)
        seen = []
        def cooperate(index, donor, *_):
            seen.append((index, donor))
            member = session.members[index]
            member.current = member._state(member._solution({1:[]}))
        with patch.object(session, '_local_step', return_value=None), \
             patch.object(session, '_cooperate', side_effect=cooperate):
            session.advance(.1, stop_callback=lambda:session.rounds >= 1)
        self.assertEqual([index for index, _ in seen], [0,1])
        self.assertIs(seen[0][1], original[1])
        self.assertIs(seen[1][1], original[0])

    def test_weighted_fleet_resume_and_clocks(self):
        data = instance({i:(1+i%3,1,2) for i in range(1,9)},
                        {i:20+i for i in range(1,9)}, trucks=2,
                        weights={i:2 for i in range(1,9)}, capacity=5, gamma=.1)
        data['vehicles'][2] = (2,3,2)
        original = copy.deepcopy(data)
        session = PopulationPersistentSearch(data, seed=4, capture_population=True)
        snapshots = []
        a = session.advance(.25, snapshots.append)
        horizon = session.cooling_horizon
        clocks = [m.elapsed for m in session.members]
        b = session.advance(.25, snapshots.append)
        self.assertEqual(session.cooling_horizon, horizon)
        self.assertGreaterEqual(b.objective, a.objective)
        self.assertGreater(b.search_steps, a.search_steps)
        self.assertTrue(all(m.elapsed >= elapsed for m, elapsed in zip(session.members, clocks)))
        self.assertLessEqual(sum(m.elapsed for m in session.members), session.elapsed)
        self.assertEqual(data, original)
        for result in [a,b,*snapshots]:
            validate_incumbent(data, result)
            for solution in result.population_members:
                validate_incumbent(data, solution)
        for member in session.members:
            ids = [i for pool in member.current.pools.values() for i in pool]
            self.assertEqual(sorted(ids), sorted(data['items']))

    def test_zero_probability_and_share_disable_cooperation(self):
        data = instance({i:(1,1,1) for i in range(1,7)}, {i:i for i in range(1,7)})
        for kwargs in [dict(cotrans_probability=0), dict(cooperation_share=0)]:
            session = PopulationPersistentSearch(data, **kwargs)
            with patch.object(session, '_cooperate', side_effect=AssertionError('cooperation disabled')):
                session.advance(.1)
            self.assertGreater(session.steps, 0)

    def test_loss_calibration_freezes_and_only_changes_cooperative_temperature(self):
        _, session = self.fixture()
        session.cooperation_temperature = 'loss'
        member = session.members[0]
        baseline = session._temperature(member, .5)
        for delta in (0, 2, 10): session._observe_cooperation_loss(delta)
        for _ in range(127): session._observe_cooperation_loss(-100)
        self.assertEqual(session._temperature(member, .5, True), baseline)
        session._observe_cooperation_loss(-100)
        base = session.cooperation_calibrated_temperature
        self.assertAlmostEqual(math.exp(-100/base), .2)
        self.assertAlmostEqual(session._temperature(member, .5, True), base*.5)
        self.assertEqual(session._temperature(member, .5), baseline)
        session._observe_cooperation_loss(-100000)
        self.assertEqual(session.cooperation_calibrated_temperature, base)
        self.assertEqual(len(session.cooperation_loss_samples), 128)
        self.assertEqual(session._temperature(member, 1, True), 1)

    def test_long_slice_waits_for_credit(self):
        _, session = self.fixture()
        session.initialized = 2
        session.cooperation_min_slice = .02
        session.local_seconds = .03  # .01s cooperation credit: below long threshold.
        with patch.object(session, '_local_step', return_value=None), \
             patch.object(session, '_cooperate', side_effect=AssertionError('insufficient credit')):
            session.advance(.1, stop_callback=lambda:session.rounds >= 1)
        self.assertEqual(session.stats['cooperation']['budget_skips'], 2)

    def test_stagnation_is_not_global_elapsed_time(self):
        _, session = self.fixture()
        session.elapsed = 100.
        member = session.members[0]
        member.elapsed = .1
        session._local_step(0, time.monotonic()+1, 1, lambda:False)
        self.assertEqual(member.restart_count, 0)

    def test_stop_warm_start_and_invalid_parameters(self):
        data, source = self.fixture()
        warm = source.members[0].current.solution
        result = population_persistent_search(data, warm_start=warm, stop_callback=lambda:True)
        self.assertEqual(result.objective, warm.objective)
        self.assertEqual(result.search_steps, 0)
        for seconds in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError): population_persistent_search(data, time_limit=seconds)
        for kwargs in (dict(population_size=1), dict(cotrans_probability=2), dict(cooperation_share=1),
                       dict(cooperation_temperature='bad'), dict(cooperation_min_slice=0),
                       dict(cooperation_min_slice=.03), dict(cooperation_min_slice=float('nan'))):
            with self.assertRaises(ValueError): PopulationPersistentSearch(data, **kwargs)
        empty = population_persistent_search(instance({},{}), time_limit=.01)
        self.assertEqual(empty.objective, 0)


if __name__ == '__main__':
    unittest.main()
