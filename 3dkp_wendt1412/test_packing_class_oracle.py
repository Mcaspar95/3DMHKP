import itertools
import random
import unittest

from ortools.sat.python import cp_model as cp
from packing_class_oracle import packing_class_oracle, _interval_model, validate_witness


def grid_feasible(items, container):
    def visit(k, placed):
        if k == len(items):
            return True
        d = items[k]
        for p in itertools.product(*(range(container[a]-d[a]+1) for a in range(3))):
            if all(any(p[a]+d[a] <= q[a] or q[a]+s[a] <= p[a] for a in range(3))
                   for q,s in placed) and visit(k+1, placed+[(p,d)]):
                return True
        return False
    return visit(0, [])


class PackingClassTests(unittest.TestCase):
    def test_against_independent_grid_enumeration(self):
        rng = random.Random(163)
        for case in range(45):
            container = (3,3,2)
            items = [tuple(rng.randint(1, container[a]) for a in range(3))
                     for _ in range(rng.randint(1,5))]
            instance = {'items':dict(enumerate(items,1))}
            expected = grid_feasible(items, container)
            status, boxes = packing_class_oracle(instance, instance['items'], container, time_limit=3)
            with self.subTest(case=case):
                self.assertEqual(status, 'FEASIBLE' if expected else 'INFEASIBLE')
                if boxes:
                    validate_witness(instance, instance['items'], container, boxes)

    def test_interval_obstructions(self):
        # Chordless C4 and chordal non-interval 3-sun test both reasons P1 fails.
        examples = [(4, {(0,1),(1,2),(2,3),(0,3)}, False),
                    (6, {(0,1),(0,2),(1,2),(0,3),(1,3),(1,4),(2,4),(0,5),(2,5)}, False),
                    (4, {(0,1),(1,2),(2,3)}, True)]
        for n, graph, expected in examples:
            pairs = list(itertools.combinations(range(n),2))
            model, _, _, edges = _interval_model(n, pairs)
            model.add_assumptions([v if p in graph else v.Not() for p,v in edges.items()])
            solver = cp.CpSolver()
            solver.parameters.num_search_workers = 1
            status = solver.solve(model)
            self.assertEqual(status in (cp.OPTIMAL,cp.FEASIBLE), expected)
            if not expected:
                self.assertTrue(solver.sufficient_assumptions_for_infeasibility())

    def test_capacity_beyond_static_triples(self):
        # Volume 8 <= 9. X and Z projections must overlap for every pair,
        # forcing four unit lengths onto Y of length 3. All triples fit.
        instance = {'items':dict(enumerate([(2,1,1)]*4,1))}
        stats = {}
        self.assertEqual(packing_class_oracle(instance, instance['items'], (3,3,1), stats=stats)[0], 'INFEASIBLE')
        self.assertGreater(stats['capacity_cuts'], 0)

    def test_guards(self):
        self.assertEqual(packing_class_oracle({'items':{}}, [], (1,1,1))[0], 'FEASIBLE')
        self.assertEqual(packing_class_oracle({'items':{}}, [], (1,1,1), time_limit=0)[0], 'UNKNOWN')
        with self.assertRaises(ValueError):
            packing_class_oracle({'items':{}}, [], (1,1,1), allow_rotations=True)

    def test_nonrobot_counterexample(self):
        from visualize_robot_counterexample import BOXES, CONTAINER
        instance = {'items':{i:d for i,(d,p) in enumerate(BOXES,1)}}
        status, boxes = packing_class_oracle(instance, instance['items'], CONTAINER, time_limit=10)
        self.assertEqual(status, 'FEASIBLE')
        validate_witness(instance, instance['items'], CONTAINER, boxes)

    def test_exact_backend_proves_optimum(self):
        from exact_benders import exact_benders
        from test_exact_benders import instance
        ins = instance([(2,2,1)]*3, container=(4,3,1))
        ins['gamma'] = 0
        ins['costs'] = {k:0 for k in ins['costs']}
        result = exact_benders(ins, time_limit=10, workers=1, use_bks=False,
                               allow_rotations=False, packing_backend='packing_class')
        self.assertEqual(result.solver_status, 'OPTIMAL')
        self.assertEqual(result.objective, 20)
        self.assertEqual(result.objective_upper_bound, 20)


if __name__ == '__main__':
    unittest.main()
