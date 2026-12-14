import random
import unittest
from itertools import combinations
from pathlib import Path

from critical_triple_sa import critical_triple_sa
from direct_graph_sa import critical_edges, decode, direct_graph_sa
from instance_io import load_instance
from visualize_robot_counterexample import BOXES


class DirectGraphTests(unittest.TestCase):
    def test_axis_cycles_rejected_but_mixed_cycle_allowed(self):
        dims = {i: (1, 1, 1) for i in range(3)}
        self.assertIsNone(decode(3, dims, [(0, 1, 0), (1, 2, 0), (2, 0, 0)]))
        self.assertIsNotNone(decode(3, dims, [(0, 1, 0), (1, 2, 1), (2, 0, 2)]))

    def test_counterexample_representable(self):
        edges = []
        for i, j in combinations(range(9), 2):
            options = [(u, v, a) for u, v in ((i, j), (j, i)) for a in range(3)
                       if BOXES[u][1][a] + BOXES[u][0][a] <= BOXES[v][1][a]]
            edges.append(options[0])
        dims = {i: BOXES[i][0] for i in range(9)}
        p = decode(9, dims, edges)
        self.assertEqual(p, [list(b[1]) for b in BOXES])

    def test_critical_reversal_theorem_random_dags(self):
        rng = random.Random(123)
        for _ in range(50):
            n = 8
            dims = {i: tuple(rng.randint(1, 10) for _ in range(3)) for i in range(n)}
            orders = [rng.sample(range(n), n) for _ in range(3)]
            edges = []
            for i, j in combinations(range(n), 2):
                a = rng.randrange(3)
                u, v = sorted((i, j), key=orders[a].index)
                edges.append((u, v, a))
            pos = decode(n, dims, edges)
            for target in range(n):
                for a in range(3):
                    for k in critical_edges(edges, pos, dims, target, a):
                        trial = edges.copy()
                        u, v, axis = trial[k]; trial[k] = (v, u, axis)
                        self.assertIsNotNone(decode(n, dims, trial))

    def test_paired_initialization_and_reproducibility(self):
        data = load_instance(Path('instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json'), m=1, gamma=0)
        _, old = critical_triple_sa(data, seed=7, seconds=None, iterations=100)
        for probability in (.8, 1):
            a, sa = direct_graph_sa(data, seed=7, seconds=None, iterations=100, guided_probability=probability)
            b, sb = direct_graph_sa(data, seed=7, seconds=None, iterations=100, guided_probability=probability)
            self.assertEqual(old['initial_objective'], sa['initial_objective'])
            self.assertEqual(a.objective, b.objective)
            self.assertEqual(sa['edges'], sb['edges'])


if __name__ == '__main__':
    unittest.main()
