import sys
sys.path.insert(1, '/Users/admin/python/3dkp_cvrp')
import unittest
from metaheuristics import Candidate, Decoder, simulated_annealing
import test_metaheuristics as existing

class PenaltyTests(unittest.TestCase):
    def test_overlap_retained_and_scored_once(self):
        instance = existing.MetaheuristicTests.two_item_instance(container=(4,2,2))
        genome = ((0,1), (0,1), (0,1), (0,0))
        candidate = Candidate((1,1), (0,1), (genome,), (((0,0,0),(1,0,0)),))
        old = Decoder(instance).decode(candidate)
        self.assertEqual(old.served, [2])
        result = Decoder(instance, penalize_overlaps=True).decode(candidate)
        self.assertEqual(result.served, [1,2])
        self.assertEqual(result.overlap_violation, 4)
        self.assertEqual(result.boundary_violation, 0)
        self.assertAlmostEqual(result.objective, 5.5)
        self.assertFalse(result.is_feasible)

    def test_touching_is_feasible(self):
        instance = existing.MetaheuristicTests.two_item_instance(container=(4,2,2))
        genome = ((0,1), (0,1), (0,1), (0,0))
        candidate = Candidate((1,1), (0,1), (genome,), (((0,0,0),(2,0,0)),))
        result = Decoder(instance, penalize_overlaps=True).decode(candidate)
        self.assertTrue(result.is_feasible)
        self.assertEqual(result.objective, 11)

    def test_native_sa(self):
        frames=[]
        result = simulated_annealing(existing.MetaheuristicTests.two_item_instance(),
            iterations=4, population_size=2, parallel_workers=1,
            absolute_relaxation_steps=2, absolute_backend='native',
            progress_interval=1, cooperative_interval=1, progress_callback=frames.append)
        self.assertIsNotNone(result.is_feasible)
        self.assertTrue(all(s.is_feasible is not None for s in frames))

if __name__ == '__main__':
    unittest.main()
