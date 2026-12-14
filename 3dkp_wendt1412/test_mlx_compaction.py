"""GPU checks for optional compaction drift; run with Metal access."""
import unittest
from mlx_relaxation import anneal_population

class CompactionTests(unittest.TestCase):
    def test_drift_on_flat_objective(self):
        # One box per chain: translating cannot change profit or create overlap.
        # Identical random streams isolate the directional bias, including at T=0.
        count = 256
        args = ([[[50., 50., 50.]]] * count, [[[1., 1., 1.]]] * count,
                [[100.]] * count, [[100., 100., 100.]] * count, [[True]] * count)
        baseline = anneal_population(*args, transitions=1, temperature=0, seed=7)
        explicit_zero = anneal_population(*args, transitions=1, temperature=0, seed=7, compaction_bias=0)
        biased = anneal_population(*args, transitions=1, temperature=0, seed=7, compaction_bias=3)
        self.assertEqual(baseline, explicit_zero)
        self.assertEqual(baseline[1], biased[1])
        self.assertEqual(baseline[4], biased[4])
        self.assertEqual(baseline[6], biased[6])
        self.assertLess(sum(sum(p[0]) for p in biased[0]), sum(sum(p[0]) for p in baseline[0]))
        for b, a in zip(biased[0], baseline[0]):
            for x, y in zip(b[0], a[0]):
                self.assertLessEqual(x, y)
                self.assertGreaterEqual(x, 0)
                self.assertLessEqual(x, 99)

    def test_invalid_bias(self):
        for bias in [-1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                anneal_population([], [], [], [], [], transitions=0, temperature=0, seed=0, compaction_bias=bias)

if __name__ == '__main__':
    unittest.main()
