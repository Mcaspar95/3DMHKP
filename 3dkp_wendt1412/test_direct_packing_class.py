import itertools
import random
import unittest
from direct_packing_class import orient_graph, direct_packing_class_oracle, library
from test_packing_class_oracle import grid_feasible
from packing_class_oracle import validate_witness


def brute_comparable(rows):
    n=len(rows)
    for order in itertools.permutations(range(n)):
        rank={v:k for k,v in enumerate(order)}
        arcs=[sum(1<<v for v in range(n) if rows[u]>>v&1 and rank[u]<rank[v]) for u in range(n)]
        if all(not (arcs[v]&~arcs[u]) for u in range(n) for v in range(n) if arcs[u]>>v&1):
            return True
    return False


class DirectPackingClassTests(unittest.TestCase):
    def test_all_five_vertex_graphs(self):
        pairs=list(itertools.combinations(range(5),2))
        for mask in range(1<<len(pairs)):
            rows=[0]*5
            for k,(u,v) in enumerate(pairs):
                if mask>>k&1:rows[u]|=1<<v;rows[v]|=1<<u
            out=orient_graph(rows)
            self.assertEqual(out is not None,brute_comparable(rows),(mask,rows))
            if out is not None:
                for u in range(5):
                    for v in range(5):
                        self.assertEqual(bool(rows[u]>>v&1),bool(out[u]>>v&1 or out[v]>>u&1))
                        if out[u]>>v&1:self.assertEqual(out[v]&~out[u],0)

    def test_random_six_vertex_graphs(self):
        rng=random.Random(413)
        for _ in range(150):
            rows=[0]*6
            for u,v in itertools.combinations(range(6),2):
                if rng.randrange(2):rows[u]|=1<<v;rows[v]|=1<<u
            self.assertEqual(orient_graph(rows) is not None,brute_comparable(rows),rows)

    def test_independent_grid(self):
        rng=random.Random(26)
        for case in range(180):
            C=(3,3,2)
            dims=[tuple(rng.randint(1,C[a]) for a in range(3)) for _ in range(rng.randint(1,6))]
            ins={'items':dict(enumerate(dims,1))}
            expected=grid_feasible(dims,C)
            status,boxes=direct_packing_class_oracle(ins,ins['items'],C,time_limit=3)
            self.assertEqual(status,'FEASIBLE' if expected else 'INFEASIBLE',(case,dims))
            if boxes:validate_witness(ins,ins['items'],C,boxes)

    def test_repeated_shapes(self):
        shapes=[(1,1,1),(2,1,1),(1,2,1),(2,2,1)]
        for counts in itertools.product(range(3),repeat=4):
            dims=[d for d,count in zip(shapes,counts) for _ in range(count)]
            ins={'items':dict(enumerate(dims,1))};C=(3,3,1)
            status,_=direct_packing_class_oracle(ins,ins['items'],C,time_limit=2)
            self.assertEqual(status,'FEASIBLE' if grid_feasible(dims,C) else 'INFEASIBLE',counts)

    def test_nonrobot(self):
        from visualize_robot_counterexample import BOXES,CONTAINER
        ins={'items':{i:d for i,(d,p) in enumerate(BOXES,1)}}
        status,boxes=direct_packing_class_oracle(ins,ins['items'],CONTAINER,time_limit=10)
        self.assertEqual(status,'FEASIBLE')
        validate_witness(ins,ins['items'],CONTAINER,boxes)

    def test_guards_and_boundaries(self):
        self.assertEqual(direct_packing_class_oracle({'items':{}},[],(1,1,1))[0],'FEASIBLE')
        ins={'items':{i:(1,1,1) for i in range(64)}}
        self.assertEqual(direct_packing_class_oracle(ins,ins['items'],(64,1,1),time_limit=5)[0],'FEASIBLE')
        self.assertEqual(direct_packing_class_oracle(ins,ins['items'],(64,1,1),time_limit=0)[0],'UNKNOWN')
        with self.assertRaises(ValueError):direct_packing_class_oracle(ins,ins['items'],(64,1,1),workers=2)

    def test_exact_backend(self):
        from exact_benders import exact_benders
        from test_exact_benders import instance
        ins=instance([(2,2,1)]*3,container=(4,3,1))
        ins['gamma']=0;ins['costs']={k:0 for k in ins['costs']}
        result=exact_benders(ins,time_limit=5,workers=1,use_bks=False,
                             allow_rotations=False,packing_backend='packing_class_direct')
        self.assertEqual(result.solver_status,'OPTIMAL')
        self.assertEqual(result.objective,20)
        self.assertEqual(result.objective_upper_bound,20)

if __name__=='__main__':unittest.main()
