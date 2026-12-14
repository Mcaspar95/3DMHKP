import itertools
import math
import unittest
from unittest.mock import patch
from truck_zero_search import TruckZeroSearch
from metaheuristics import Placement
from integrated_search import validate_incumbent
from test_vlsi_sa import instance

class TruckZeroTests(unittest.TestCase):
    def make(self, **kw):
        return TruckZeroSearch(instance({1:(1,1,1),2:(1,1,1),3:(1,1,1)},
                                        {1:10,2:10,3:10},trucks=2,**kw),seed=4)

    def test_initial_partition_and_truck_zero_cover_all(self):
        s=self.make(container=(1,1,1))
        served=[i for e in s.current.values() for i in e.pool]
        self.assertEqual(sorted(served+list(s.truck_zero)),[1,2,3])
        self.assertEqual(len(set(served)),len(served))
        self.assertTrue(all(e.status=='FEASIBLE' for e in s.current.values()))
        for e in s.current.values():self.assertEqual(sorted(p.customer for p in e.packing),list(e.pool))
        validate_incumbent(s.instance,s.best)

    def test_partial_witness_not_lower_bound(self):
        s=self.make();e=s._entry(1,[1,2,3]);e.status='UNKNOWN';e.lower=-math.inf
        self.assertFalse(s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))]))
        self.assertEqual(e.status,'UNKNOWN');self.assertEqual(e.lower,-math.inf)

    def test_necessary_capacity_proof(self):
        s=self.make(container=(1,1,1));e=s._entry(1,[1,2])
        self.assertEqual(e.status,'INFEASIBLE')
        s=self.make(weights={1:2,2:2,3:2},capacity=3)
        self.assertEqual(s._entry(1,[1,2]).status,'INFEASIBLE')

    def test_shape_witness_relabels_customers(self):
        s=self.make();s.patterns.clear()
        e=s._entry(1,[1]);s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))])
        f=s._entry(2,[2]);f.status='UNKNOWN';f.lower=-math.inf
        s._visit(f,2,lambda:False)
        self.assertEqual(f.status,'FEASIBLE');self.assertEqual([p.customer for p in f.packing],[2])

    def test_unknown_oracle_is_not_infeasibility(self):
        s=self.make();e=s._entry(1,[1,2,3]);e.status='UNKNOWN';e.lower=-math.inf
        with patch('truck_zero_search.packing_oracle',return_value=('UNKNOWN',None)):
            s._pack_exact(e,1,.01,lambda:False)
        self.assertEqual(e.status,'UNKNOWN');self.assertEqual(e.lower,-math.inf)
        self.assertFalse(s.infeasible_patterns)

    def test_proven_shape_infeasibility_cuts_superset(self):
        s=self.make();s.patterns.clear();e=s._entry(1,[1,2]);e.status='UNKNOWN'
        with patch('truck_zero_search.packing_oracle',return_value=('INFEASIBLE',None)):
            s._pack_exact(e,1,.01,lambda:False)
        f=s._entry(2,[1,2,3]);f.status='UNKNOWN'
        s._visit(f,2,lambda:False)
        self.assertEqual(f.status,'INFEASIBLE')

    def test_fixed_set_route_bound_is_valid(self):
        s=self.make(gamma=1);e=s._entry(1,[1,2,3]);c=s.instance['costs']
        optimum=min(sum(c[a,b] for a,b in zip((0,*p,0),(0,*p,0)[1:])) for p in itertools.permutations(e.pool))
        self.assertGreaterEqual(e.upper,30-optimum)
        s._offer(e,1,[Placement(i,(i-1,0,0),(1,1,1)) for i in e.pool])
        self.assertLessEqual(e.lower,30-optimum)

    def test_proposals_preserve_disjoint_partition(self):
        s=self.make(container=(1,1,1))
        for _ in range(50):
            p,_=s._proposal();ids=[i for e in p.values() for i in e.pool]
            self.assertEqual(len(ids),len(set(ids)))
            self.assertTrue(set(ids)<=set(s.instance['items']))

    def test_unknown_proposal_never_accepted(self):
        s=self.make();e=s._entry(1,[1,2,3]);e.status='UNKNOWN';e.lower=-math.inf
        empty=s._entry(2,[]);old=s.current.copy()
        with patch.object(s,'_proposal',return_value=({1:e,2:empty},{1})),patch.object(s,'_visit'),patch.object(s,'_refinement_allowance',return_value=0):
            s.advance(.1,max_steps=1)
        self.assertEqual(s.current,old)
        self.assertEqual(s.stats['mandatory_unknown'],1)

    def test_search_returns_valid_full_loads_and_zero_is_unserved(self):
        s=self.make(container=(2,1,1));r=s.advance(.1,max_steps=100)
        validate_incumbent(s.instance,r)
        for e in s.current.values():
            self.assertEqual(e.status,'FEASIBLE')
            self.assertEqual(sorted(p.customer for p in e.packing),list(e.pool))

    def test_fractional_geometry_rejected_not_rounded(self):
        with self.assertRaises(ValueError):
            TruckZeroSearch(instance({1:(1.5,1,1)},{1:10}))

if __name__=='__main__':unittest.main()
