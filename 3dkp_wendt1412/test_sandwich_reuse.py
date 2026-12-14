"""Regression coverage for frontier admission, reuse priority and fallback."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from sandwich_search import AllocationEntry, SandwichSearch
from test_vlsi_sa import instance

class ReuseTests(unittest.TestCase):
    def fixture(self, **options):
        search=SandwichSearch(instance({1:(1,1,1),2:(1,1,1)},{1:30,2:30},trucks=2),
                              bound_share=.2, **options)
        cold=AllocationEntry((1,), (1,), 0., 100.)
        warm=AllocationEntry((2,), (2,), 0., 10.)
        cold.visits=warm.visits=3
        search.current={1:cold,2:warm}
        return search,cold,warm

    def run_refinement(self, search):
        with patch.object(search,'_refinement_allowance',return_value=.1), \
             patch.object(search,'_refine_bounds') as bound, \
             patch.object(search,'_refine_inner') as primal:
            search._refine_current(0,10,lambda:False)
            return bound.call_args,primal.call_args

    def test_strict_admission_falls_back_to_primal(self):
        s,c,w=self.fixture(bound_min_visits=10,bound_resume_first=True)
        b,p=self.run_refinement(s)
        self.assertIsNone(b)
        self.assertIs(p.args[0],c)
        self.assertEqual(s.stats['bound_admission_deferred'],1)
        c.visits=10
        b,p=self.run_refinement(s)
        self.assertIs(b.args[0],c)
        self.assertIsNone(p)

    def test_resume_priority_over_larger_cold_gap(self):
        s,c,w=self.fixture(bound_min_visits=10,bound_resume_first=True)
        c.visits=10
        w.bound_search=SimpleNamespace(complete=False)
        b,p=self.run_refinement(s)
        self.assertIs(b.args[0],w)
        self.assertEqual(s.stats['bound_resume_selections'],1)
        self.assertIsNone(p)

    def test_completed_frontier_has_no_resume_priority(self):
        s,c,w=self.fixture(bound_min_visits=10,bound_resume_first=True)
        c.visits=10
        w.bound_search=SimpleNamespace(complete=True)
        b,_=self.run_refinement(s)
        self.assertIs(b.args[0],c)
        self.assertEqual(s.stats['bound_resume_selections'],0)

    def test_defaults_keep_gap_priority_and_three_visit_admission(self):
        s,c,w=self.fixture()
        w.bound_search=SimpleNamespace(complete=False)
        b,_=self.run_refinement(s)
        self.assertIs(b.args[0],c)

    def test_primal_selection_unchanged_when_bound_credit_spent(self):
        s,c,w=self.fixture(bound_min_visits=10,bound_resume_first=True)
        w.bound_search=SimpleNamespace(complete=False)
        s.stats['bound_seconds']=100
        b,p=self.run_refinement(s)
        self.assertIsNone(b)
        self.assertIs(p.args[0],c)

    def test_validation(self):
        for value in (True,2,3.5):
            with self.assertRaises(ValueError):
                self.fixture(bound_min_visits=value)
        with self.assertRaises(ValueError):
            self.fixture(bound_resume_first='yes')

if __name__=='__main__':
    unittest.main()
