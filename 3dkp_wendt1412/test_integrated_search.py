import copy
import time
import unittest
from unittest.mock import patch

from integrated_search import AXES, IntegratedSearch, integrated_search
from metaheuristics import Placement, validate_solution
from test_vlsi_sa import instance


class IntegratedSearchTests(unittest.TestCase):
    def check(self, data, solution):
        validate_solution(data, solution)
        ids = [p.customer for boxes in solution.packing.values() for p in boxes]
        self.assertEqual(sorted(ids), solution.served)
        self.assertEqual(len(ids), len(set(ids)))
        for boxes in solution.packing.values():
            for p in boxes:
                self.assertEqual(sorted(p.dims), sorted(data['items'][p.customer]))

    def test_rotation_in_every_coordinate_frame(self):
        data = instance({7: (3, 2, 1)}, {7: 10}, container=(1, 3, 2))
        session = IntegratedSearch(data)
        for axes in AXES:
            solution = session._solution({1: session._pack(1, [7], axes)})
            self.check(data, solution)
            self.assertEqual(solution.served, [7])

    def test_weighted_heterogeneous_and_resume(self):
        data = instance({i: (1+i % 3, 1, 2) for i in range(1, 9)},
                        {i: 20+i for i in range(1, 9)}, trucks=2,
                        weights={i: 2 for i in range(1, 9)}, capacity=5, gamma=.1)
        data['vehicles'][2] = (2, 3, 2)
        original = copy.deepcopy(data)
        session = IntegratedSearch(data, seed=4)
        snapshots = []
        first = session.advance(.2, progress_callback=snapshots.append)
        steps = first.search_steps
        second = session.advance(.2, progress_callback=snapshots.append)
        self.assertGreater(second.search_steps, steps)
        self.assertGreaterEqual(second.objective, first.objective)
        for result in [first, second, *snapshots]:
            self.check(data, result)
        self.assertEqual([s.objective for s in snapshots], sorted(s.objective for s in snapshots))
        self.assertEqual(data, original)
        resumed = integrated_search(data, time_limit=.1, warm_start=second)
        self.assertGreaterEqual(resumed.objective, second.objective)

    def test_stop_and_invalid_budget(self):
        data = instance({1: (1, 1, 1)}, {1: 4})
        result = integrated_search(data, stop_callback=lambda: True)
        self.assertEqual(result.search_steps, 0)
        for seconds in [0, -1, float('inf'), float('nan')]:
            with self.assertRaises(ValueError): integrated_search(data, time_limit=seconds)

    def test_empty_and_impossible(self):
        for data in [instance({}, {}), instance({1: (9, 9, 9)}, {1: 9})]:
            result = integrated_search(data, time_limit=.02)
            self.check(data, result)
            self.assertEqual(result.served, [])

    def test_unaffected_vehicle_preserved(self):
        data = instance({1: (1, 1, 1), 2: (1, 1, 1)}, {1: 10, 2: 20}, trucks=2)
        session = IntegratedSearch(data)
        boxes = {1: [Placement(1, (0, 0, 0), (1, 1, 1))],
                 2: [Placement(2, (2, 0, 0), (1, 1, 1))]}
        old = session._solution(boxes)
        new = session._solution({1: [], 2: boxes[2]}, old, {1})
        self.assertIs(new.packing[2], boxes[2])
        self.assertIs(new.routes[2], old.routes[2])
        self.check(data, new)

    def test_partial_proposal_not_published_at_deadline(self):
        data = instance({1: (1, 1, 1)}, {1: 4})
        session = IntegratedSearch(data)
        session.initialized = True
        before = session.best
        # A solver call that exhausts the slice must not corrupt the incumbent.
        with patch.object(session, '_proposal', side_effect=lambda: (
                time.sleep(.03) or ('priority', {1: [1]}, {1: AXES[0]}, {1}))):
            result = session.advance(.01)
        self.assertEqual(result.objective, before.objective)
        self.check(data, result)


class IntegrationBoundaryTests(unittest.TestCase):
    def test_unprofitable_remote_visit_is_removed(self):
        data = instance({1: (1, 1, 1), 50: (1, 1, 1)}, {1: 10, 50: 1}, gamma=1)
        session = IntegratedSearch(data)
        solution = session._solution({1: [Placement(1, (0, 0, 0), (1, 1, 1)),
                                          Placement(50, (1, 0, 0), (1, 1, 1))]})
        self.assertEqual(solution.served, [1])
        self.assertEqual(solution.objective, 8)
        validate_solution(data, solution)

    def test_invalid_warm_start_rejected(self):
        from dataclasses import replace
        data = instance({1: (1, 1, 1)}, {1: 4})
        session = IntegratedSearch(data)
        solution = session._solution({1: [Placement(1, (0, 0, 0), (1, 1, 1))]})
        invalid = replace(solution, packing={1: [Placement(1, (0, 0, 0), (.5, 1, 1))]})
        with self.assertRaisesRegex(ValueError, 'orientation'):
            IntegratedSearch(data, warm_start=invalid)

    def test_knapsack_timeout_not_cached_as_final_result(self):
        from metaheuristics import Decoder
        data = instance({1: (1, 1, 1)}, {1: 4})
        decoder = Decoder(data)
        result = decoder._solve_knapsack([1], (4, 2, 2), deadline=time.monotonic()-1)
        self.assertEqual(len(result), 1)
        self.assertEqual(decoder._knapsack_cache, {})
        decoder._solve_knapsack([1], (4, 2, 2))
        self.assertTrue(decoder._knapsack_cache)

    def test_shape_swap_keeps_geometry_and_checks_payload(self):
        from dataclasses import replace
        data = instance({1: (1, 1, 1), 2: (1, 1, 1)}, {1: 20, 2: 20},
                        trucks=2, weights={1: 1, 2: 2}, capacity=3)
        session = IntegratedSearch(data)
        old = session._solution({1: [Placement(1, (0, 0, 0), (1, 1, 1))],
                                 2: [Placement(2, (2, 0, 0), (1, 1, 1))]})
        session.current = session._state(old)
        with patch.object(session.rng, 'choices', return_value=['shape_swap']):
            name, pools, axes, affected = session._proposal()
        self.assertEqual(affected, {1, 2})
        packing = {v: [replace(p, customer=pools[v][0]) for p in old.packing[v]] for v in affected}
        new = session._solution(packing, old, affected)
        validate_solution(data, new)
        self.assertEqual(new.packing[2][0].position, (2, 0, 0))
        self.assertEqual(new.packing[1][0].customer, 2)

    def test_gui_registers_integrated_search(self):
        from gui import PARAMETERS
        self.assertIn('Integrated Search', PARAMETERS)
        from gui import SolverGUI
        from types import SimpleNamespace
        def variable(value): return SimpleNamespace(get=lambda: value)
        gui = SimpleNamespace(algorithm=variable('Integrated Search'), param_vars={},
                              seed=variable('42'), time_limit=variable(''),
                              trucks=variable('5'), gamma=variable('1'))
        trucks, gamma, kwargs = SolverGUI._read_arguments(gui)
        self.assertEqual((trucks, gamma), (5, 1))
        self.assertEqual(kwargs, {'seed': 42, 'time_limit': 300.0})


if __name__ == '__main__': unittest.main()
