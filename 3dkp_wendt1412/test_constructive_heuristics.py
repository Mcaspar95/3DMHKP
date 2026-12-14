import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

from constructive_heuristics import HEURISTICS, run_heuristic
from instance_io import load_instance
from metaheuristics import validate_solution


class ConstructiveHeuristicTests(unittest.TestCase):
    def test_constructive_forwards_deadline_to_packing(self):
        from metaheuristics import Decoder
        instance = load_instance(Path(__file__).with_name('instances') / 'BL9.json')
        with patch.object(Decoder, '_solve_knapsack', return_value=[]) as solve:
            result = run_heuristic(instance, 'Constructive knapsack', deadline=.5)
        validate_solution(instance, result)
        self.assertTrue(solve.called)
        self.assertTrue(all(call.kwargs['deadline'] == .5 for call in solve.call_args_list))

    def test_all_constructors_return_valid_packings(self):
        instance = load_instance(Path(__file__).with_name('instances') / 'BL9.json')
        for name in HEURISTICS:
            with self.subTest(name=name):
                result = run_heuristic(instance, name, seed=42)
                validate_solution(instance, result)
                self.assertGreater(result.revenue, 0)
                self.assertEqual(result.search_steps, 0)
                self.assertGreaterEqual(result.elapsed_seconds, 0)
        self.assertEqual(run_heuristic(instance, 'AnchorRepair constructive seed').revenue, 5799)

    def test_weighted_multiple_trucks_and_reproducibility(self):
        instance = load_instance(Path(__file__).with_name('instances') / 'BL9.json', gamma=1)
        instance['m'] = 2
        instance['vehicles'][2] = instance['vehicles'][1]
        instance['weights'] = {i: 1 for i in instance['items']}
        instance['weight_capacity'] = 3
        for name in HEURISTICS:
            with self.subTest(name=name):
                if name.startswith('Historical'):
                    with self.assertRaisesRegex(ValueError, 'weight capacity'):
                        run_heuristic(instance, name)
                    continue
                first = run_heuristic(instance, name, seed=7)
                second = run_heuristic(instance, name, seed=7)
                validate_solution(instance, first)
                self.assertLessEqual(len(first.served), 6)
                self.assertEqual(replace(first, elapsed_seconds=None),
                                 replace(second, elapsed_seconds=None))


if __name__ == '__main__':
    unittest.main()
