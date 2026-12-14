import itertools
import unittest
from ghost_truck_search import GhostTruckSearch
from integrated_search import validate_incumbent
from metaheuristics import Placement
from test_vlsi_sa import instance

class GhostTruckTests(unittest.TestCase):
    def make(self, **kw):
        return GhostTruckSearch(instance({1:(1,1,1),2:(1,1,1),3:(1,1,1)},
                                         {1:30,2:20,3:10},trucks=2,**kw),seed=42)

    def test_overcapacity_allocation_has_finite_partial_witness(self):
        s=self.make(container=(1,1,1),gamma=1);e=s._entry(1,[1,2,3])
        s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))])
        self.assertEqual(e.status,'FEASIBLE')
        self.assertEqual(e.packing_profit,30)
        self.assertEqual(sorted(e.tour[1:-1]),[1,2,3])
        self.assertEqual(e.lower,30-s.helper.decoder._route_cost(e.tour))
        self.assertGreaterEqual(e.upper,e.lower)

    def test_packing_only_revenue_no_ghost_revenue(self):
        s=self.make(container=(1,1,1),gamma=1);e=s._entry(1,[1,2])
        s._offer(e,1,[Placement(2,(0,0,0),(1,1,1))],tour=[0,2,0])
        self.assertEqual(e.packing_profit,20)
        self.assertEqual(set(e.tour[1:-1]),{1,2})
        self.assertEqual(e.delivery_tour,(0,2,0))

    def test_clean_archive_has_no_ghost_visits(self):
        s=self.make(container=(1,1,1));e=s._entry(1,[1,2,3]);empty=s._entry(2,[])
        s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))])
        from dataclasses import replace
        s.best=replace(s.best,objective=-1)
        s._record({1:e,2:empty},0,None)
        validate_incumbent(s.instance,s.best)
        self.assertEqual(s.best.served,[1]);self.assertEqual(s.best.routes[1],[0,1,0])

    def test_nonmetric_cleanup_recomputed_not_assumed_improving(self):
        d=instance({1:(1,1,1),2:(1,1,1)},{1:20,2:0},container=(1,1,1),trucks=2,gamma=1)
        d['costs']={(0,1):10,(1,0):10,(0,2):1,(2,0):1,(1,2):1,(2,1):1}
        s=GhostTruckSearch(d);e=s._entry(1,[1,2]);s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))])
        self.assertEqual(e.lower,8)
        self.assertEqual(e.delivery_lower,0)

    def test_bounds_enclose_exact_surrogate_small_instance(self):
        s=self.make(container=(1,1,1),gamma=1)
        for n in range(1,4):
            ids=list(range(1,n+1));e=s._entry(1,ids);c=s.instance['costs']
            tour=min(sum(c[a,b] for a,b in zip([0,*p,0],[*p,0])) for p in itertools.permutations(ids))
            optimum=max(s.revenues[i] for i in ids)-tour
            s._visit(e,1,lambda:False)
            self.assertLessEqual(e.lower,optimum+1e-7);self.assertGreaterEqual(e.upper,optimum-1e-7)

    def test_weight_constraint_applies_to_packed_subset(self):
        s=self.make(weights={1:2,2:2,3:2},capacity=2);e=s._entry(1,[1,2,3])
        s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))])
        self.assertEqual(e.packing_profit,30)
        self.assertFalse(s._offer(e,1,[Placement(1,(0,0,0),(1,1,1)),Placement(2,(1,0,0),(1,1,1))]))

    def test_inner_optimizes_revenue_and_has_valid_subset_warm_start(self):
        s=self.make(container=(1,1,1),gamma=1);e=s._entry(1,[1,2,3])
        s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))]);engine=s._inner(e,1)
        self.assertEqual(engine.instance['gamma'],0)
        self.assertEqual(engine.best.objective,30)
        validate_incumbent(engine.instance,engine.best)

    def test_shape_template_still_reusable(self):
        s=self.make(container=(1,1,1));s.patterns.clear()
        e=s._entry(1,[1]);s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))])
        f=s._entry(2,[3]);f.packing_profit=0
        s._visit(f,2,lambda:False)
        self.assertEqual(f.packing_profit,10)
        self.assertEqual([p.customer for p in f.packing],[3])

    def test_short_search_is_valid_and_uses_no_packing_oracle(self):
        s=self.make(container=(1,1,1),gamma=1);r=s.advance(.1,max_steps=100)
        validate_incumbent(s.instance,r)
        self.assertEqual(s.stats['packing_calls'],0)
        for e in s.current.values():
            self.assertEqual(sorted(e.tour[1:-1]),list(e.pool))
            self.assertTrue(set(p.customer for p in e.packing)<=set(e.pool))

if __name__=='__main__':unittest.main()
