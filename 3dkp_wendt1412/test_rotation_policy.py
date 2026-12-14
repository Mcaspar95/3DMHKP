"""Orientation restrictions must affect proposals, constructors and exact search."""
import unittest
from dataclasses import replace
from test_exact_benders import instance
from metaheuristics import Decoder, Candidate, Placement, validate_solution
from constructive_heuristics import HEURISTICS, run_heuristic
from allocation_search import PackingFrontier, AllocationSearch
from historical_hybrid import _vehicle_instance


class RotationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.data = instance([(3, 2, 1), (1, 1, 1)], container=(2, 3, 1))
        self.data['gamma'] = 0

    def test_native_and_python_greedy(self):
        for native in (True, False):
            decoder = Decoder(self.data, allow_rotations=False)
            if not native:
                decoder._native = None
            packing = decoder._greedy_pack([1, 2], (2, 3, 1))
            self.assertEqual([p.customer for p in packing], [2])
        self.assertEqual(len(Decoder(self.data)._greedy_pack([1, 2], (2, 3, 1))), 1)
        self.assertNotIn('allow_rotations', self.data)

    def test_all_constructors(self):
        fixed = {**self.data, 'allow_rotations': False}
        for name in HEURISTICS:
            with self.subTest(name=name):
                result = run_heuristic(self.data, name, seed=1, allow_rotations=False)
                validate_solution(fixed, result)
                self.assertNotIn(1, result.served)

    def test_bl40_layer_identity(self):
        from instance_io import load_instance
        data = load_instance("instances/BL40.json", m=1, gamma=0)
        for name in ("Historical HEUR3", "Historical HEUR4"):
            for rotations in (True, False):
                result = run_heuristic(data, name, allow_rotations=rotations)
                validate_solution({**data, "allow_rotations": rotations}, result)

    def test_frontier(self):
        for rotations in (True, False):
            frontier = PackingFrontier(self.data['items'], (2, 3, 1), [1], rotations)
            while frontier.pending and frontier.packing is None:
                frontier.step()
            self.assertEqual(frontier.packing is not None, rotations)

    def test_nested_and_validation(self):
        fixed = {**self.data, 'allow_rotations': False}
        self.assertFalse(_vehicle_instance(fixed, 1, {1, 2})['allow_rotations'])
        result = Decoder(self.data).decode(Candidate((1, 1), (0, 1)))
        validate_solution(self.data, result)
        with self.assertRaisesRegex(ValueError, 'orientation'):
            validate_solution(fixed, result)
        self.assertFalse(AllocationSearch(self.data, 1, [1, 2], allow_rotations=False).allow_rotations)

if __name__ == '__main__': unittest.main()
