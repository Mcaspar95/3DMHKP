import random
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

from native_graph import NativeGraph
from direct_graph_sa import decode, can_insert, critical_edges, direct_graph_sa
from instance_io import load_instance


class NativeGraphTests(unittest.TestCase):
    def test_random_graphs_mutations_and_rollbacks(self):
        rng = random.Random(18)
        for _ in range(20):
            n = 9
            dims = {i: tuple(rng.randint(1, 10) for a in range(3)) for i in range(n)}
            orders = [rng.sample(range(n), n) for a in range(3)]
            edges = []
            for i, j in combinations(range(n), 2):
                a = rng.randrange(3)
                u, v = sorted((i, j), key=orders[a].index)
                edges.append((u, v, a))
            graph = NativeGraph(n, dims, edges)
            try:
                for move in range(25):
                    pos = decode(n, dims, edges)
                    self.assertEqual(graph.decode(), pos)
                    target, axis = rng.randrange(n), rng.randrange(3)
                    self.assertEqual(graph.critical_edges(pos, target, axis), critical_edges(edges, pos, dims, target, axis))
                    k = rng.randrange(len(edges)); old = edges[k]
                    u, v, a = old
                    for b in range(3):
                        if a != b:
                            for s, t in ((u, v), (v, u)):
                                self.assertEqual(graph.can_insert(s, t, b), can_insert(edges, s, t, b))
                    trial = (v, u, rng.randrange(3))
                    edges[k] = trial; graph.set_edge(k, trial)
                    decoded = decode(n, dims, edges)
                    self.assertEqual(graph.decode(), decoded)
                    if decoded is None or rng.random() < .5:
                        edges[k] = old; graph.set_edge(k, old)
                        # Critical tracing must use accepted, not rejected trial coordinates.
                        self.assertEqual(graph.critical_edges(pos, target, axis), critical_edges(edges, pos, dims, target, axis))
            finally:
                graph.close()
            with self.assertRaises(RuntimeError):
                graph.decode()

    def test_empty_single_float_and_tied_paths(self):
        for dims, edges in [({}, []), ({0:(.5, 1.5, 2.5)}, []),
            ({i:(1., 1., 1.) for i in range(3)}, [(0,2,0),(1,2,0),(0,1,1)])]:
            graph = NativeGraph(len(dims), dims, edges)
            self.assertEqual(graph.decode(), decode(len(dims), dims, edges))
            if len(dims) == 3:
                pos = graph.decode()
                self.assertEqual(graph.critical_edges(pos, 2, 0), [0, 1])
            graph.close()

    def test_backend_trajectory_parity(self):
        for name in ('ep3-20-C-C-50', 'ep3-60-U-R-90'):
            data = load_instance(Path('instances/Pisinger_Egeblad_09') / (name+'.json'), m=1, gamma=0)
            for transfer in (0., .5, 1.):
                kwargs = dict(seed=2, seconds=None, iterations=500, guided_probability=.8,
                              axis_transfer_probability=transfer, collect_history=True)
                a, sa = direct_graph_sa(data, backend='python', **kwargs)
                b, sb = direct_graph_sa(data, backend='native', **kwargs)
                self.assertEqual(a.objective, b.objective)
                for key in ('edges','positions','steps','accepted','guided_moves','cycle_rejections',
                            'transfer_proposals','accepted_transfers','transfer_cycle_rejections'):
                    self.assertEqual(sa[key], sb[key])
                self.assertEqual([(h['step'], h['objective']) for h in sa['history']],
                                 [(h['step'], h['objective']) for h in sb['history']])

    def test_missing_native_fallback_and_explicit_failure(self):
        data = dict(m=1, gamma=0, vehicles={1:(2,2,2)}, items={1:(1,1,1)}, revenues={1:1})
        with patch('native_graph.library', side_effect=RuntimeError('compiler unavailable')):
            _, stats = direct_graph_sa(data, seconds=None, iterations=1)
            self.assertEqual(stats['backend'], 'python')
            self.assertIn('compiler unavailable', stats['backend_fallback'])
            with self.assertRaises(RuntimeError):
                direct_graph_sa(data, seconds=None, iterations=1, backend='native')


if __name__ == '__main__':
    unittest.main()
