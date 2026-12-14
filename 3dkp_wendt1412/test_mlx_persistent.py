"""Run on a Metal-enabled host: python -m unittest test_mlx_persistent."""
import random
import time
import unittest

from integrated_search import validate_incumbent
from metaheuristics import Placement
from persistent_search import PersistentSearch
from test_vlsi_sa import instance


class MLXPersistentTests(unittest.TestCase):
    def test_randomized_exact_insertion_parity(self):
        rng = random.Random(872)
        for trial in range(16):
            items = {i: tuple(rng.randint(1, 5) for _ in range(3)) for i in range(1, 31)}
            data = instance(items, {i: i+10 for i in items}, container=(14, 13, 12),
                            weights={i: i % 4+1 for i in items}, capacity=65)
            cpu = PersistentSearch(data)
            gpu = PersistentSearch(data, repair_backend='mlx')
            packing = []
            for i in items:
                expected = cpu._insert(i, 1, packing, time.monotonic()+30)
                actual = gpu._insert(i, 1, packing, time.monotonic()+30)
                self.assertEqual(expected, actual, (trial, i))
                if expected:
                    packing.append(expected)
            validate_incumbent(data, cpu._solution({1: packing}))
            self.assertGreater(gpu.mlx_insertion.stats['pair_tests'], 0)
            retained = packing[:-4]
            selected = {p.customer for p in retained}
            pending = [i for i in items if i not in selected]
            rng.shuffle(pending)
            expected, actual = list(retained), list(retained)
            cpu._refill(pending, 1, expected, time.monotonic()+30)
            gpu._refill(pending, 1, actual, time.monotonic()+30)
            self.assertEqual(expected, actual, trial)
            validate_incumbent(data, cpu._solution({1: actual}))

    def test_rotation_touching_weight_deadline_and_fallback(self):
        data = instance({1: (1, 3, 2), 2: (3, 2, 1)}, {1: 1, 2: 2},
                        container=(2, 3, 2), weights={1: 1, 2: 1}, capacity=2)
        cpu = PersistentSearch(data)
        gpu = PersistentSearch(data, repair_backend='mlx')
        packing = [Placement(1, (0, 0, 0), (1, 3, 2))]
        expected = cpu._insert(2, 1, packing, time.monotonic()+30)
        self.assertEqual(gpu._insert(2, 1, packing, time.monotonic()+30), expected)
        self.assertEqual(expected.position, (1, 0, 0))
        self.assertIsNone(gpu._insert(2, 1, packing, time.monotonic()-1))
        data['weight_capacity'] = 1
        self.assertIsNone(gpu._insert(2, 1, packing, time.monotonic()+30))
        data['weight_capacity'] = 2
        fractional = [Placement(1, (.5, 0, 0), (1, 3, 2))]
        self.assertEqual(cpu._insert(2, 1, fractional, time.monotonic()+30),
                         gpu._insert(2, 1, fractional, time.monotonic()+30))
        self.assertEqual(gpu.mlx_insertion.stats['unsupported'], 1)

    def test_resume_and_snapshots(self):
        data = instance({i: (i % 3+1, 2, 1) for i in range(1, 30)},
                        {i: 10+i for i in range(1, 30)}, trucks=2, gamma=.1,
                        weights={i: 2 for i in range(1, 30)}, capacity=12)
        session = PersistentSearch(data, seed=4, repair_backend='mlx')
        snapshots = []
        a = session.advance(.6, progress_callback=snapshots.append)
        b = session.advance(.6, progress_callback=snapshots.append)
        self.assertGreaterEqual(b.objective, a.objective)
        self.assertGreater(b.search_steps, a.search_steps)
        for result in [a, b, *snapshots]:
            validate_incumbent(data, result)


if __name__ == '__main__':
    unittest.main()
