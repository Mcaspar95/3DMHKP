"""GPU tests require Metal access; failures must not be silently skipped."""
from itertools import combinations
import random
import unittest

from direct_graph_sa import decode
from mlx_graph import MLXGraphBatch, encode_states
from visualize_robot_counterexample import BOXES


class MLXGraphTests(unittest.TestCase):
    def check(self,dims,states):
        graph = MLXGraphBatch(dims,states)
        expected=[decode(len(dims),dict(enumerate(dims)),e) for e in states]
        for backend in ('metal','tensor'):
            pos,valid=graph.decode(backend)
            graph.mx.eval(pos,valid)
            self.assertEqual(valid.tolist(),[p is not None for p in expected])
            for actual,reference in zip(pos.tolist(),expected):
                if reference is not None:self.assertEqual(actual,reference)

    def test_cycles_and_singleton(self):
        self.check([(2,3,4)],[[]])
        self.check([(1,1,1)]*3,[[(0,1,0),(1,2,0),(2,0,0)],
                              [(0,1,0),(1,2,1),(2,0,2)],
                              [(0,1,0),(0,2,0),(1,2,0)]])

    def test_random_mutations(self):
        rng=random.Random(112)
        for n in (5,17,60):
            dims=[tuple(rng.randint(1,20) for a in range(3)) for i in range(n)]
            states=[]
            for _ in range(10):
                orders=[rng.sample(range(n),n) for a in range(3)]
                edges=[]
                for i,j in combinations(range(n),2):
                    a=rng.randrange(3);u,v=sorted((i,j),key=orders[a].index)
                    edges.append((u,v,a))
                states.append(edges.copy())
                k=rng.randrange(len(edges));u,v,a=edges[k];edges[k]=(v,u,rng.randrange(3))
                states.append(edges)
            self.check(dims,states)

    def test_counterexample_and_profit(self):
        dims=[b[0] for b in BOXES];edges=[]
        for i,j in combinations(range(9),2):
            options=[(u,v,a) for u,v in ((i,j),(j,i)) for a in range(3)
                     if BOXES[u][1][a]+BOXES[u][0][a]<=BOXES[v][1][a]]
            edges.append(options[0])
        graph=MLXGraphBatch(dims,[edges])
        for backend in ('metal','tensor'):
            pos,valid,profit=graph.evaluate((900,90,9),[1]*9,backend)
            self.assertEqual(profit.tolist(),[9]);self.assertEqual(valid.tolist(),[True])
            self.assertEqual(pos.tolist(),[[list(b[1]) for b in BOXES]])

    def test_removed_edge_can_lower_distances(self):
        dims=[(2,2,2)]*3
        self.check(dims,[[(0,1,0),(1,2,0),(0,2,0)],
                         [(1,0,1),(1,2,0),(0,2,0)]])

    def test_input_guards(self):
        with self.assertRaises(ValueError):encode_states([(2**30,1,1)]*3,[[]])
        with self.assertRaises(ValueError):encode_states([(1.5,1,1)],[[]])
        with self.assertRaises(ValueError):encode_states([(1,1,1)]*2,[[(0,1,0),(1,0,1)]])


if __name__=='__main__':unittest.main()
