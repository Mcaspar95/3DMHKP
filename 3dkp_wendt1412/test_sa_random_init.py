import random
import unittest
from metaheuristics import (Decoder, _random_absolute_candidate, _neighbor,
                           _cooperative_neighbor, simulated_annealing)
import test_metaheuristics as fixtures

class RandomSATests(unittest.TestCase):
    def test_random_overlapping_start(self):
        d = Decoder(fixtures.MetaheuristicTests.two_item_instance(container=(3,3,3)), penalize_overlaps=True)
        c = _random_absolute_candidate(d, random.Random(5))
        s = d.decode(c)
        self.assertEqual(s.served, [1,2])
        self.assertGreater(s.overlap_violation, 0)
        self.assertAlmostEqual(s.boundary_violation, 0)
        self.assertEqual(c, _random_absolute_candidate(d, random.Random(5)))
        for point in c.absolute_positions[0]:
            self.assertTrue(all(0 <= x <= 1 for x in point))
        self.assertNotEqual(c.absolute_positions[0][0][0], c.absolute_positions[0][0][1])

    def test_moves_and_cooperation_keep_coordinates(self):
        d = Decoder(fixtures.MetaheuristicTests.two_item_instance(container=(5,5,5)), penalize_overlaps=True)
        rng = random.Random(10)
        c = _random_absolute_candidate(d, rng)
        moved = False
        for _ in range(100):
            nxt = _neighbor(c, d, rng)
            self.assertTrue(nxt.absolute_positions)
            moved |= nxt.absolute_positions != c.absolute_positions
            c = nxt
        self.assertTrue(moved)
        peer = _random_absolute_candidate(d, rng)
        nxt = _cooperative_neighbor(c, peer, {1,2}, d, rng)
        self.assertTrue(nxt.absolute_positions)

    def test_initial_callback_has_overlaps_without_boundary_violations(self):
        frames=[]
        simulated_annealing(fixtures.MetaheuristicTests.two_item_instance(container=(3,3,3)),
            iterations=0, population_size=4, seed=12, capture_population=True,
            progress_callback=frames.append, absolute_backend='native')
        for s in frames[0].population_members:
            self.assertGreater(s.overlap_violation, 0)
            self.assertAlmostEqual(s.boundary_violation, 0)

if __name__ == '__main__':
    unittest.main()
