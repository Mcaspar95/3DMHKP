import random
import unittest
from pathlib import Path
from critical_triple_sa import binding_edges, critical_triple_sa, propose, ranks_of, relation
from instance_io import load_instance
from metaheuristics import Decoder


class CriticalTripleTests(unittest.TestCase):
    def test_all_tied_paths_are_retained(self):
        genome = ((0, 1, 2), (0, 1, 2), (2, 0, 1), (0, 0, 0))
        dims = {i: (1, 1, 1) for i in range(3)}
        pos = {0: (0, 0, 0), 1: (0, 0, 1), 2: (1, 0, 0)}
        self.assertEqual(binding_edges(genome, pos, dims, 2, 0), [(0, 2), (1, 2)])

    def test_guidance_changes_binding_constraint_and_can_recover_box(self):
        genome = ((0, 1), (0, 1), (1, 0), (0, 0))
        pos, dims = {0: (0, 0, 0), 1: (1, 0, 0)}, {0: (1, 1, 1), 1: (1, 1, 1)}
        for seed in range(20):
            trial, guided = propose(genome, pos, dims, {0: 1, 1: 10}, (1, 2, 2), random.Random(seed), 1)
            self.assertTrue(guided)
            self.assertNotEqual(relation(ranks_of(trial), 0, 1), (0, 1, 0))
            for sequence in trial[:3]:
                self.assertEqual(sorted(sequence), [0, 1])
        # A deterministic search recovers the second box and preserves feasibility.
        data = dict(m=1, gamma=0, vehicles={1: (1, 2, 2)}, items={1: (1, 1, 1), 2: (1, 1, 1)}, revenues={1: 1, 2: 10})
        result, _ = critical_triple_sa(data, seconds=None, iterations=100)
        self.assertEqual(result.objective, 11)

    def test_paths_match_decoder_and_search_is_reproducible(self):
        data = load_instance(Path('instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json'), m=1, gamma=0)
        decoder = Decoder(data, allow_rotations=False)
        n, rng = len(decoder.customers), random.Random(9)
        genome = tuple(tuple(rng.sample(range(n), n)) for _ in range(3)) + ((0,) * n,)
        _, dims, pos = decoder._sequence_triple_state(decoder.customers, data['vehicles'][1], genome)
        ranks = ranks_of(genome)
        for i in range(n):
            for axis in range(3):
                expected = max([0] + [pos[j][axis] + dims[j][axis] for j in range(n)
                                      if j != i and relation(ranks, j, i) == (j, i, axis)])
                self.assertEqual(pos[i][axis], expected)
                edges = binding_edges(genome, pos, dims, i, axis)
                self.assertEqual(bool(edges), pos[i][axis] > 0)
        a, da = critical_triple_sa(data, seconds=None, iterations=100, seed=2)
        b, db = critical_triple_sa(data, seconds=None, iterations=100, seed=2)
        self.assertEqual(a.objective, b.objective)
        self.assertEqual(da['genome'], db['genome'])

    def test_empty_and_single_box(self):
        for items in ({}, {1: (1, 1, 1)}):
            data = dict(m=1, gamma=0, vehicles={1: (2, 2, 2)}, items=items, revenues={i: 1 for i in items})
            solution, _ = critical_triple_sa(data, seconds=None, iterations=2)
            self.assertEqual(solution.objective, len(items))


if __name__ == '__main__':
    unittest.main()
