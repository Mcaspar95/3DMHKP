"""Reachability oracle, trajectory compatibility, and transfer search checks."""
import importlib.util
from itertools import combinations
from pathlib import Path
import random
import unittest

from direct_graph_sa import can_insert, decode, direct_graph_sa
from instance_io import load_instance


class AxisTransferTests(unittest.TestCase):
    def test_transfer_cycle_in_destination(self):
        edges = [(0, 1, 0), (1, 2, 1), (2, 0, 1)]
        self.assertFalse(can_insert(edges, 0, 1, 1))
        self.assertTrue(can_insert(edges, 1, 0, 1))
        self.assertTrue(can_insert(edges, 0, 1, 2))

    def test_reachability_matches_full_decode_for_all_transfer_options(self):
        rng = random.Random(91)
        n = 7
        dims = {i: (1, 2, 3) for i in range(n)}
        for _ in range(30):
            orders = [rng.sample(range(n), n) for a in range(3)]
            edges = []
            for i, j in combinations(range(n), 2):
                a = rng.randrange(3)
                u, v = sorted((i, j), key=orders[a].index)
                edges.append((u, v, a))
            for k, (u, v, a) in enumerate(edges):
                for b in range(3):
                    if b == a:
                        continue
                    for s, t in ((u, v), (v, u)):
                        trial = edges.copy(); trial[k] = (s, t, b)
                        self.assertEqual(can_insert(edges, s, t, b), decode(n, dims, trial) is not None)

    def test_zero_transfer_preserves_previous_trajectory(self):
        source = Path('experiments/direct_graph_1000moves_20261118/source_snapshot/direct_graph_sa.py')
        spec = importlib.util.spec_from_file_location('old_direct_graph', source)
        old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        data = load_instance(Path('instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json'), m=1, gamma=0)
        for probability in (.8, 1.):
            _, previous = old.direct_graph_sa(data, seed=3, seconds=None, iterations=100, guided_probability=probability)
            _, current = direct_graph_sa(data, seed=3, seconds=None, iterations=100, guided_probability=probability)
            for key in ('initial_objective', 'steps', 'accepted', 'guided_moves', 'cycle_rejections', 'edges', 'positions'):
                self.assertEqual(previous[key], current[key])

    def test_search_changes_axes_and_is_reproducible(self):
        data = load_instance(Path('instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json'), m=1, gamma=0)
        kwargs = dict(seed=3, seconds=None, iterations=300, guided_probability=.8, axis_transfer_probability=.5)
        a, sa = direct_graph_sa(data, **kwargs)
        b, sb = direct_graph_sa(data, **kwargs)
        self.assertEqual(a.objective, b.objective)
        self.assertEqual(sa['edges'], sb['edges'])
        self.assertGreater(sa['best_axis_changes'], 0)
        self.assertGreater(sa['accepted_transfers'], 0)
        self.assertGreater(sa['guided_reversals'], 0)
        self.assertLessEqual(sa['transfer_cycle_rejections'], sa['cycle_rejections'])


if __name__ == '__main__':
    unittest.main()
