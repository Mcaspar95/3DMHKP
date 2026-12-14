import copy
import itertools
import random
import unittest
import time
from dataclasses import replace

from metaheuristics import Placement
from population_persistent import PopulationPersistentSearch
from types import SimpleNamespace
from unittest.mock import patch

from integrated_search import validate_incumbent
from sandwich_search import SandwichSearch, sandwich_search
from test_vlsi_sa import instance


class SandwichTests(unittest.TestCase):
    def test_time_cooling_is_independent_of_moves_and_survives_resume(self):
        data = instance({1: (1, 1, 1)}, {1: 10}, trucks=2)
        a = SandwichSearch(data, initial_temperature=100, minimum_temperature=.01,
                           master_cooling_horizon=20)
        b = SandwichSearch(data, initial_temperature=100, minimum_temperature=.01,
                           master_cooling_horizon=20)
        for i in range(100):
            a._cool_master(i/10)
        b._cool_master(9.9)
        self.assertAlmostEqual(a.temperature, b.temperature)
        a._cool_master(20)
        self.assertAlmostEqual(a.temperature, .01)
        a._cool_master(40)
        self.assertAlmostEqual(a.temperature, .01)
        legacy = SandwichSearch(data, initial_temperature=100, cooling=.5)
        legacy._cool_master(1)
        self.assertEqual(legacy.temperature, 50)

    def test_inner_budget_charges_setup_and_overruns_and_only_current_revisits(self):
        data = instance({1: (1, 1, 1)}, {1: 10}, trucks=2)
        session = SandwichSearch(data, inner_time_share=.25, bound_share=0)
        entry = session._entry(1, [1])
        session.current = {1: entry, 2: session._entry(2, [])}
        entry.visits = 3
        clock = [1.]
        def overrun(e, v, seconds, stopped):
            self.assertIs(e, entry)
            self.assertLessEqual(seconds, .1)
            clock[0] += .4
        with patch('sandwich_search.time.monotonic', side_effect=lambda: clock[0]), \
             patch.object(session, '_refine_inner', side_effect=overrun) as refine:
            entry.visits = 2
            session._refine_current(0., 10., lambda: False)
            refine.assert_not_called()
            entry.visits = 3
            session._refine_current(0., 10., lambda: False)
            self.assertAlmostEqual(session.inner_wall_seconds, .4)
            session._refine_current(0., 10., lambda: False)
            self.assertEqual(refine.call_count, 1)
            # A resumed call retains the debt; waiting while idle earns no credit.
            session.elapsed = 1.4
            clock[0] = 100.
            session._refine_current(100., 110., lambda: False)
            self.assertEqual(refine.call_count, 1)
        session.inner_time_share = 0
        with patch.object(session, '_refine_inner') as refine:
            session.advance(.02, max_steps=10)
            refine.assert_not_called()

    def test_bounds_against_exhaustive_directed_optional_tours(self):
        # Unit cubes make packing exactly a cardinality constraint. Enumerate
        # every subset/order independently, including negative-revenue nodes.
        for seed in range(8):
            rng = random.Random(seed)
            data = instance({i: (1, 1, 1) for i in range(1, 5)},
                            {i: rng.randint(-2, 14) for i in range(1, 5)},
                            container=(3, 1, 1), weights={1: 0, 2: 1, 3: 2, 4: 3},
                            capacity=3, gamma=1)
            data['costs'] = {(a, b): rng.random()*7 for a in range(5) for b in range(5) if a != b}
            session = SandwichSearch(data)
            for size in range(5):
                for pool in itertools.combinations(range(1, 5), size):
                    optimum = 0
                    for count in range(min(3, size)+1):
                        for selected in itertools.permutations(pool, count):
                            if sum(data['weights'][i] for i in selected) > 3:
                                continue
                            route = (0, *selected, 0)
                            cost = sum(data['costs'][a, b] for a, b in zip(route, route[1:])) if selected else 0
                            optimum = max(optimum, sum(data['revenues'][i] for i in selected)-cost)
                    entry = session._entry(1, pool)
                    previous = (entry.lower, entry.upper)
                    for _ in range(18):
                        self.assertLessEqual(entry.lower, optimum+1e-8)
                        self.assertGreaterEqual(entry.upper+1e-8, optimum)
                        if not entry.refinements:
                            session._visit(entry, 1, lambda: False)
                        session._tighten(entry, 1)
                        self.assertGreaterEqual(entry.lower, previous[0])
                        self.assertLessEqual(entry.upper, previous[1]+1e-8)
                        previous = (entry.lower, entry.upper)
                    validate_incumbent(data, session._fleet({1: entry}))

    def test_cache_identity_and_heterogeneous_trucks(self):
        data = instance({1: (1, 2, 3), 2: (1, 1, 1)}, {1: 9, 2: 3}, trucks=3)
        data['vehicles'][3] = (1, 1, 1)
        session = SandwichSearch(data)
        a = session._entry(1, [2, 1])
        self.assertIs(a, session._entry(2, [1, 2]))
        b = session._entry(3, [1, 2])
        self.assertIsNot(a, b)
        self.assertEqual(b.eligible, (2,))
        self.assertEqual(b.upper, 3)
        original_upper = a.upper
        session._visit(a, 1, lambda: False)
        self.assertGreater(a.lower, 0)
        self.assertLessEqual(a.upper, original_upper)

    def test_refinement_improves_both_sides(self):
        data = instance({1: (1, 1, 1), 2: (1, 1, 1)}, {1: 10, 2: 10}, gamma=1)
        session = SandwichSearch(data)
        entry = session._entry(1, [1, 2])
        upper = entry.upper
        session._visit(entry, 1, lambda: False)
        self.assertGreater(entry.lower, 0)
        self.assertEqual(entry.upper, upper)
        session._visit(entry, 1, lambda: False)
        self.assertLess(entry.upper, upper)
        self.assertGreater(entry.version, 0)
        self.assertEqual(entry.relaxation_stage, 1)

    def test_resume_warm_start_and_no_mutation(self):
        data = instance({i: (1+i % 3, 1, 2) for i in range(1, 9)},
                        {i: 20+i for i in range(1, 9)}, trucks=2,
                        weights={i: 2 for i in range(1, 9)}, capacity=5, gamma=.1)
        data['vehicles'][2] = (2, 3, 2)
        original = copy.deepcopy(data)
        a = SandwichSearch(data, seed=4, inner_slice_seconds=.005)
        snapshots = []
        first = a.advance(10, max_steps=30, progress_callback=snapshots.append)

        temperature = a.temperature
        second = a.advance(10, max_steps=30)
        self.assertEqual(second.search_steps, 60)
        self.assertLessEqual(a.temperature, temperature)
        self.assertGreaterEqual(second.objective, first.objective)
        for result in [first, second, *snapshots]:
            validate_incumbent(data, result)
        resumed = sandwich_search(data, time_limit=.02, warm_start=second)
        self.assertGreaterEqual(resumed.objective, second.objective)
        self.assertEqual(data, original)
        data['revenues'][1] = 999
        self.assertNotEqual(a.instance['revenues'][1], 999)

    def test_scores_recomputed_after_current_entry_refined(self):
        data = instance({1: (1, 1, 1)}, {1: 10}, trucks=2)
        session = SandwichSearch(data)
        # A no-op revisits the same mutable entries; its score difference must
        # remain zero despite tightening, and it must be accepted.
        with patch.object(session, '_proposal', return_value=(session.current.copy(), set(session.vehicles))):
            session.advance(10, max_steps=3)
        self.assertEqual(session.stats['accepted'], 3)

    def test_stop_empty_zero_capacity_and_invalid(self):
        for data in [instance({}, {}), instance({1: (9, 9, 9)}, {1: 9}),
                     instance({1: (1, 1, 1)}, {1: 9}, weights={1: 0}, capacity=0)]:
            result = sandwich_search(data, time_limit=.02)
            validate_incumbent(data, result)
        data = instance({1: (1, 1, 1)}, {1: 4})
        session = SandwichSearch(data)
        result = session.advance(.02, stop_callback=lambda: True)
        self.assertEqual(result.search_steps, 0)
        self.assertEqual(session.stats['refinements'], 0)
        for seconds in [0, -1, float('inf'), float('nan')]:
            with self.assertRaises(ValueError): sandwich_search(data, time_limit=seconds)
        for kwargs in [dict(cooling=0), dict(initial_temperature=-1), dict(minimum_temperature=0),
                       dict(inner_time_share=-.1), dict(inner_time_share=1),
                       dict(inner_time_share=float('nan')), dict(master_cooling_horizon=0),
                       dict(master_cooling_horizon=float('inf'))]:
            with self.assertRaises(ValueError): SandwichSearch(data, **kwargs)
        data['gamma'] = 1
        data['costs'][0, 1] = -1
        with self.assertRaisesRegex(ValueError, 'nonnegative'): SandwichSearch(data)

    def test_partition_bounds_are_not_reported_as_global_certificate(self):
        data = instance({1: (1, 1, 1)}, {1: 4}, trucks=2)
        result = sandwich_search(data, time_limit=.01)
        self.assertIsNone(result.objective_upper_bound)
        self.assertIsNone(result.relative_gap)

    def test_cache_eviction_preserves_active_entries(self):
        data = instance({i: (1, 1, 1) for i in range(1, 7)},
                        {i: 10 for i in range(1, 7)}, trucks=2)
        session = SandwichSearch(data, cache_limit=3, inner_slice_seconds=.005)
        result = session.advance(10, max_steps=40)
        self.assertLessEqual(len(session.cache), 3)
        self.assertGreater(session.stats['evictions'], 0)
        for entry in session.current.values():
            self.assertTrue(any(cached is entry for cached in session.cache.values()))
        validate_incumbent(data, result)

    def test_live_inner_resume_pool_isolation_and_paused_clock(self):
        data = instance({i: (2, 2, 1) for i in range(1, 5)},
                        {i: 10+i for i in range(1, 5)}, container=(3, 3, 1), trucks=2)
        session = SandwichSearch(data, inner_slice_seconds=.03, inner_cooling_horizon=12)
        entry = session._entry(2, [1, 2, 3])
        session._visit(entry, 2, lambda: False)
        session._visit(entry, 2, lambda: False)
        engine = entry.inner
        self.assertIsNotNone(engine)
        self.assertEqual(set(engine.instance['items']), {1, 2, 3})
        self.assertEqual(engine.instance['vehicles'], {1: data['vehicles'][2]})
        self.assertTrue(all(a in (0, 1, 2, 3) and b in (0, 1, 2, 3)
                            for a, b in engine.instance['costs']))
        before = (entry.lower, entry.upper, engine.elapsed, engine.steps)
        other = session._entry(1, [3, 4])
        session._visit(other, 1, lambda: False)
        session._visit(other, 1, lambda: False)
        self.assertEqual(engine.elapsed, before[2])
        session._visit(entry, 2, lambda: False)
        self.assertIs(entry.inner, engine)
        self.assertGreater(engine.elapsed, before[2])
        self.assertGreater(engine.steps, before[3])
        self.assertEqual(engine.cooling_horizon, 12)
        self.assertGreaterEqual(entry.lower, before[0])
        self.assertLessEqual(entry.upper, before[1])
        for member in engine.members:
            self.assertLessEqual(set(member.current.solution.served), {1, 2, 3})
            validate_incumbent(engine.instance, member.current.solution)

    def test_live_eviction_preserves_witness_and_cooling_age(self):
        data = instance({i: (2, 2, 1) for i in range(1, 5)},
                        {i: 10 for i in range(1, 5)}, container=(3, 3, 1), trucks=2)
        session = SandwichSearch(data, active_inner_limit=1, inner_slice_seconds=.02,
                                 inner_cooling_horizon=7)
        entry = session._entry(1, [1, 2])
        session._visit(entry, 1, lambda: False)
        session._visit(entry, 1, lambda: False)
        engine = entry.inner
        before = (entry.lower, entry.upper, entry.packing, entry.tour, entry.inner_seconds)
        other = session._entry(2, [3, 4])
        session._inner(other, 2)
        self.assertIsNone(entry.inner)
        self.assertEqual((entry.lower, entry.upper, entry.packing, entry.tour, entry.inner_seconds), before)
        resumed = session._inner(entry, 1)
        self.assertIsNot(resumed, engine)
        self.assertEqual(resumed.elapsed, before[4])
        self.assertEqual(resumed.cooling_horizon, 7)
        self.assertGreaterEqual(resumed.best.objective, before[0])
        self.assertEqual(len(session.active_inners), 1)

    def test_neighbor_retains_geometry_and_does_not_mutate_parent(self):
        data = instance({i: (1, 1, 1) for i in range(1, 5)},
                        {i: 10 for i in range(1, 5)}, trucks=2)
        session = SandwichSearch(data)
        previous = session._entry(1, [1, 2])
        placements = [Placement(1, (2, 1, 1), (1, 1, 1)),
                      Placement(2, (0, 0, 0), (1, 1, 1))]
        session._offer(previous, 1, placements)
        before = (previous.lower, previous.packing, previous.tour)
        entry = session._entry(1, [1, 3])
        session._inherit(entry, previous, 1)
        self.assertEqual(entry.packing, (placements[0],))
        self.assertEqual((previous.lower, previous.packing, previous.tour), before)
        fleet = session._fleet({1: entry, 2: session._entry(2, [2, 4])})
        validate_incumbent(data, fleet)
        with self.assertRaisesRegex(ValueError, 'outside'):
            session._offer(entry, 1, [placements[1]])

    def test_single_truck_uses_original_engine_seed_budget_and_options(self):
        data = instance({i: (2, 2, 1) for i in range(1, 5)},
                        {i: 10 for i in range(1, 5)}, container=(3, 3, 1))
        session = SandwichSearch(data, seed=9, inner_population_size=3,
                                 inner_cooperation_share=.2, inner_cooling_horizon=300)
        baseline = PopulationPersistentSearch(data, seed=9, population_size=3,
                                             cooperation_share=.2, cooling_horizon=300)
        advance = PopulationPersistentSearch.advance
        requests = []
        def short_run(engine, seconds, **kwargs):
            requests.append((engine, seconds))
            if len(requests) == 1:
                self.assertEqual(engine.instance, baseline.instance)
                self.assertEqual(engine.rng.getstate(), baseline.rng.getstate())
                self.assertEqual([m.rng.getstate() for m in engine.members],
                                 [m.rng.getstate() for m in baseline.members])
            return advance(engine, min(.03, seconds), **kwargs)
        with patch.object(PopulationPersistentSearch, 'advance', short_run), \
             patch.object(session.helper, '_pack', side_effect=AssertionError('Unexpected greedy wrapper')):
            first = session.advance(.4)
            second = session.advance(.4)
        self.assertEqual(len(requests), 2)
        self.assertGreater(requests[0][1], .3)
        self.assertGreater(requests[1][1], .3)
        self.assertIs(requests[0][0], requests[1][0])
        self.assertGreater(second.search_steps, first.search_steps)
        self.assertGreaterEqual(second.objective, first.objective)
        self.assertEqual(requests[1][0].cooling_horizon, 300)
        validate_incumbent(data, second)

    def test_inner_can_explore_below_archived_lower_bound(self):
        data = instance({i: (2, 2, 1) for i in range(1, 4)},
                        {i: 10 for i in range(1, 4)}, container=(3, 3, 1), trucks=2)
        session = SandwichSearch(data, inner_slice_seconds=.02)
        entry = session._entry(1, [1, 2, 3])
        session._visit(entry, 1, lambda: False)
        engine = session._inner(entry, 1)
        member = engine.members[0]
        lower = entry.lower
        proposal = member._state(member._solution({1: []}))
        stat = member.stats['priority']
        with patch.object(member.rng, 'random', return_value=0.):
            engine._accept(member, proposal, 100., time.monotonic(), stat)
        self.assertEqual(member.current.solution.objective, 0)
        self.assertEqual(entry.lower, lower)
        self.assertEqual(engine.best.objective, lower)

    def test_gui_arguments(self):
        from gui import SolverGUI, PARAMETERS
        variable = lambda value: SimpleNamespace(get=lambda: value)
        gui = SimpleNamespace(algorithm=variable('Sandwich Search'), param_vars={},
                              seed=variable('42'), time_limit=variable(''),
                              trucks=variable('5'), gamma=variable('1'))
        self.assertIn('Sandwich Search', PARAMETERS)
        self.assertEqual(SolverGUI._read_arguments(gui), (5, 1., dict(seed=42, time_limit=300.)))
        gui.param_vars = {key: variable(default) for key, _, default, _ in PARAMETERS['Sandwich Search']}
        _, _, kwargs = SolverGUI._read_arguments(gui)
        kwargs['time_limit'] = .01
        data = instance({1: (1, 1, 1)}, {1: 4})
        validate_incumbent(data, sandwich_search(data, **kwargs))


if __name__ == '__main__':
    unittest.main()
