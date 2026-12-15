import unittest

from anchor_sa import anchor_repair_simulated_annealing
from metaheuristics import validate_solution
from native_anchor import backend


class NativeAnchorLargeTests(unittest.TestCase):
    @staticmethod
    def instance(n):
        return {
            "name": f"native-{n}",
            "n": n,
            "m": 1,
            "vehicles": {1: (30, 30, 1)},
            "items": {i: (1 + i % 4, 1 + (i // 4) % 4, 1) for i in range(1, n + 1)},
            "revenues": {i: i for i in range(1, n + 1)},
            "costs": {},
            "gamma": 0.0,
            "allow_rotations": True,
        }

    def test_native_boundaries_and_timed_execution(self):
        backend()
        for n in (128, 129, 191, 192, 193, 199, 200):
            with self.subTest(n=n):
                instance = self.instance(n)
                snapshots = []
                result = anchor_repair_simulated_annealing(
                    instance, iterations=10**9, seed=7, time_limit=0.1,
                    population_size=1, cotrans_probability=0, schedule="reheating",
                    progress_callback=snapshots.append,
                )
                validate_solution(instance, result)
                self.assertGreater(result.search_steps, 0)
                self.assertTrue(snapshots)
                self.assertEqual(result.absolute_backend, "historical-anchor")
                self.assertGreaterEqual(result.revenue, snapshots[0].best_feasible_solution.revenue)

    def test_rejects_more_than_200(self):
        with self.assertRaisesRegex(ValueError, "1–200 boxes"):
            anchor_repair_simulated_annealing(
                self.instance(201), seed=7, time_limit=0.1, population_size=1,
                cotrans_probability=0, schedule="reheating",
            )


if __name__ == "__main__":
    unittest.main()