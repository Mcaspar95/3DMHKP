"""Run with Metal available to verify explicit backend selection."""
import unittest
from unittest.mock import patch
from metaheuristics import simulated_annealing
import test_metaheuristics as fixtures

class MLXBackendTests(unittest.TestCase):
    def test_explicit_mlx_zero_relax_steps_never_creates_cpu_pool(self):
        instance = fixtures.MetaheuristicTests.two_item_instance(container=(3,3,3))
        frames = []
        with patch('metaheuristics.ProcessPoolExecutor',
                   side_effect=AssertionError('CPU pool created')):
            result = simulated_annealing(instance, iterations=2, population_size=2,
                cooperative_interval=1, absolute_backend='mlx',
                absolute_relaxation_steps=0, progress_callback=frames.append)
        self.assertEqual(result.absolute_backend, 'mlx')
        self.assertEqual(frames[0].absolute_backend, 'mlx')
        self.assertIsNotNone(result.acceptance_rate)

    def test_explicit_mlx_rejects_unsupported_capacity(self):
        instance = fixtures.MetaheuristicTests.two_item_instance(capacity=10)
        with self.assertRaisesRegex(ValueError, 'weight capacity'):
            simulated_annealing(instance, absolute_backend='mlx')

if __name__ == '__main__':
    unittest.main()
