import itertools
import random
import unittest
from routing_bounds import completion_rows, tsp_lower_bound
from test_exact_benders import instance, brute_force
from exact_benders import exact_benders

class RoutingBoundsTests(unittest.TestCase):
    def test_every_route_and_omission_with_directed_nonmetric_costs(self):
        rng=random.Random(29)
        for symmetric in (False,True):
            for case in range(6):
                costs={(a,b):rng.randrange(0,25) for a in range(5) for b in range(5) if a!=b}
                if symmetric:
                    for a,b in itertools.combinations(range(5),2): costs[b,a]=costs[a,b]
                ins=instance([(1,1,1)]*4,m=2,revenues=[0,3,8,12],costs=costs)
                cert=completion_rows(ins,0)
                optimum=min(sum(costs[a,b] for a,b in zip((0,)+p,p+(0,))) for p in itertools.permutations(range(1,5)))
                self.assertLessEqual(cert['tsp_lower'],optimum)
                for order in itertools.permutations(range(1,5)):
                    for kept in range(5):
                        for split in range(kept+1):
                            routes=[order[:split],order[split:kept]]
                            travel=sum(sum(costs[a,b] for a,b in zip((0,)+r,r+(0,))) for r in routes if r)
                            omitted=order[kept:];lost=sum(ins['revenues'][i] for i in omitted)
                            for budget,bounds in cert['rows']:
                                if budget is None or lost<=budget:
                                    self.assertGreaterEqual(travel+sum(bounds[i] for i in omitted),cert['tsp_lower']-cert['merge_allowance'])
    def test_enabled_and_disabled_match_brute_force(self):
        for revenues in ([0,3,8],[-2,4,10],[1,1,1]):
            ins=instance([(1,1,1)]*3,m=2,revenues=revenues)
            expected=brute_force(ins)
            for enabled in (False,True):
                result=exact_benders(ins,time_limit=10,workers=1,use_bks=False,routing_bounds=enabled)
                self.assertEqual(result.solver_status,'OPTIMAL')
                self.assertEqual(result.objective,expected)
    def test_integral_float_costs_from_instance_loader(self):
        ins=instance([(1,1,1)]*3)
        ins['costs']={edge:float(value) for edge,value in ins['costs'].items()}
        result=exact_benders(ins,time_limit=5,workers=1,use_bks=False)
        self.assertEqual(result.solver_status,'OPTIMAL')
        self.assertEqual(result.objective,brute_force(ins))

    def test_single_customer_empty_and_stop(self):
        ins=instance([(1,1,1)],revenues=[0])
        cert=completion_rows(ins,0)
        self.assertEqual(cert['tsp_lower'],2)
        self.assertGreaterEqual(cert['rows'][0][1][1],2)
        self.assertEqual(tsp_lower_bound({},[0]),0)
        self.assertEqual(completion_rows(ins,0,stop_callback=lambda:True)['rows'],[])

if __name__=='__main__':unittest.main()
