import copy
import itertools
import math
import random
import unittest
from unittest.mock import patch

from exact_benders import exact_benders, packing_oracle, _validate


def instance(items, m=1, container=(3,3,3), revenues=None, weights=None, capacity=None, costs=None):
    n=len(items)
    return dict(n=n,m=m,items=dict(enumerate(items,1)),vehicles={k:container for k in range(1,m+1)},
        revenues=dict(enumerate(revenues or [10]*n,1)),weights=dict(enumerate(weights,1)) if weights else {},
        weight_capacity=capacity,coords={i:(i,0) for i in range(n+1)},gamma=1,
        costs=costs or {(i,j):1 for i in range(n+1) for j in range(n+1) if i!=j})


def grid_pack(items,C):
    def place(todo,placed):
        if not todo:return True
        for dims in set(itertools.permutations(todo[0])):
            for p in itertools.product(*(range(C[a]-dims[a]+1) for a in range(3))):
                if all(any(p[a]+dims[a]<=q[a] or q[a]+d[a]<=p[a] for a in range(3)) for q,d in placed):
                    if place(todo[1:],placed+[(p,dims)]):return True
        return False
    return place(items,[])


def brute_force(ins):
    ids=sorted(ins['items']);best=0
    cache={}
    for assignment in itertools.product(range(ins['m']+1),repeat=len(ids)):
        score=0;feasible=True
        for k in ins['vehicles']:
            subset=tuple(i for i,a in zip(ids,assignment) if a==k)
            if (k,subset) not in cache:
                weight=sum(ins['weights'].get(i,0) for i in subset)
                if (ins['weight_capacity'] is not None and weight>ins['weight_capacity']) or not grid_pack([ins['items'][i] for i in subset],ins['vehicles'][k]):
                    cache[k,subset]=None
                elif not subset:cache[k,subset]=0
                else:
                    cost=min(sum(ins['costs'][a,b] for a,b in zip((0,)+p,p+(0,))) for p in itertools.permutations(subset))
                    cache[k,subset]=sum(ins['revenues'][i] for i in subset)-cost
            value=cache[k,subset]
            if value is None:feasible=False;break
            score+=value
        if feasible:best=max(best,score)
    return best


class ExactBendersTests(unittest.TestCase):
    def test_volume_relaxation_needs_geometry_cut(self):
        ins=instance([(2,2,2)]*2)
        s=exact_benders(ins,time_limit=10,workers=1,use_bks=False)
        self.assertEqual(s.solver_status,'OPTIMAL');self.assertEqual(s.objective,8)
        self.assertGreater(s.benders_cuts,0);self.assertEqual(s.objective_upper_bound,8)

    def test_matches_independent_enumeration(self):
        rng=random.Random(7)
        for case in range(6):
            ins=instance([rng.choice([(1,1,1),(2,1,1),(2,2,1)]) for _ in range(4)],m=2,container=(2,2,1),
                         revenues=[rng.randint(1,9) for _ in range(4)],weights=[rng.randint(1,3) for _ in range(4)],capacity=4,
                         costs={(i,j):rng.randint(1,5) for i in range(5) for j in range(5) if i!=j})
            with self.subTest(case=case):
                s=exact_benders(ins,time_limit=15,workers=1,use_bks=False)
                self.assertEqual(s.solver_status,'OPTIMAL')
                self.assertEqual(s.objective,brute_force(ins));_validate(ins,s)

    def test_rotation_and_infeasibility(self):
        ins=instance([(3,2,1)])
        status,boxes=packing_oracle(ins,[1],(1,3,2),workers=1)
        self.assertEqual(status,'FEASIBLE');self.assertEqual(boxes[0].dims,(1,3,2))
        self.assertEqual(packing_oracle(ins,[1],(1,1,1))[0],'INFEASIBLE')

    def test_fixed_orientation_oracle_and_warm_start(self):
        ins=instance([(3,2,1)],container=(1,3,2))
        self.assertEqual(packing_oracle(ins,[1],(1,3,2),allow_rotations=False)[0],'INFEASIBLE')
        rotated=exact_benders(ins,time_limit=5,workers=1,use_bks=False)
        with self.assertRaisesRegex(ValueError,'Rotated incumbent'):
            exact_benders(ins,warm_start=rotated,allow_rotations=False)

    def test_fixed_orientation_cache_distinguishes_dimension_order(self):
        ins=instance([(1,3,1),(3,1,1)],container=(3,1,1),revenues=[20,10])
        result=exact_benders(ins,time_limit=10,workers=1,use_bks=False,allow_rotations=False)
        self.assertEqual(result.solver_status,'OPTIMAL')
        self.assertEqual(result.served,[2])
        self.assertEqual(result.objective,8)
        _validate(ins,result,allow_rotations=False)

    def test_unknown_packing_does_not_cut_or_claim_optimal(self):
        ins=instance([(1,1,1)])
        with patch('exact_benders.packing_oracle',return_value=('UNKNOWN',None)) as oracle:
            s=exact_benders(ins,time_limit=10,workers=1,use_bks=False,stop_callback=lambda:oracle.call_count>=1)
        self.assertEqual(s.solver_status,'STOPPED');self.assertEqual(s.benders_cuts,0)
        self.assertGreater(s.objective_upper_bound,s.objective)

    def test_timeout_returns_valid_incumbent_without_proof(self):
        ins=instance([(1,1,1)]*3,m=2)
        s=exact_benders(ins,time_limit=.000001,workers=1,use_bks=False)
        self.assertEqual(s.solver_status,'TIME_LIMIT');self.assertEqual(s.objective,0)
        self.assertEqual(s.objective_upper_bound,30);_validate(ins,s)

    def test_nonintegral_inputs_rejected(self):
        ins=instance([(1,1,1)])
        ins['costs'][0,1]=1.25
        with self.assertRaisesRegex(ValueError,'does not round'):exact_benders(ins)

    def test_invalid_incumbent_rejected(self):
        ins=instance([(1,1,1)])
        s=exact_benders(ins,time_limit=5,workers=1,use_bks=False)
        s.revenue+=100
        with self.assertRaisesRegex(ValueError,'totals'):exact_benders(ins,warm_start=s)

    def test_negative_profit_can_leave_everyone_unserved(self):
        ins=instance([(1,1,1)],revenues=[1])
        s=exact_benders(ins,time_limit=5,workers=1,use_bks=False)
        self.assertEqual(s.solver_status,'OPTIMAL');self.assertEqual(s.served,[])

if __name__=='__main__':unittest.main()
