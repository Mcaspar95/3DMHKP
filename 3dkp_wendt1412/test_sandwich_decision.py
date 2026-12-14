"""Same-draw decision refinement, cancellation, and budget regression tests."""
import unittest
from unittest.mock import patch
from sandwich_search import AllocationEntry, SandwichSearch
from test_vlsi_sa import instance


class DecisionRefinementTests(unittest.TestCase):
    def fixture(self):
        data=instance({1:(1,1,1),2:(1,1,1)},{1:30,2:30},trucks=2)
        search=SandwichSearch(data,bound_share=.2,bound_focus='decision',initial_temperature=1)
        old=AllocationEntry((1,), (1,), 10., 10.)
        new=AllocationEntry((2,), (2,), 0., 40.)
        empty=AllocationEntry((), (), 0., 0.)
        search.current={1:old,2:empty}
        return search,{1:new,2:empty},old,new

    def test_upper_tightening_can_reverse_same_draw_acceptance(self):
        search,proposal,old,new=self.fixture()
        clock=[1.]
        def tighten(entry,vehicle,seconds,stopped):
            self.assertIs(entry,new)
            self.assertLessEqual(seconds,.1)
            entry.upper=4.
            clock[0]+=.01
        with patch('sandwich_search.time.monotonic',side_effect=lambda:clock[0]), \
             patch.object(search,'_refine_bounds',side_effect=tighten):
            result=search._refine_decision(proposal,-1.,0.,10.,lambda:False)
        self.assertEqual(result,(True,False,False,True))
        self.assertEqual(search.stats['decision_refined_proposal'],1)
        self.assertEqual(search.stats['decision_resolved'],1)
        self.assertAlmostEqual(search.inner_wall_seconds,.01)
        self.assertEqual(old.upper,10.)

    def test_current_tightening_can_reverse_same_draw_rejection(self):
        search,proposal,old,new=self.fixture()
        old.lower,old.upper=0.,40.
        new.lower,new.upper=10.,10.
        def tighten(entry,*args):
            self.assertIs(entry,old)
            entry.upper=4.
        with patch('sandwich_search.time.monotonic',return_value=1.), \
             patch.object(search,'_refine_bounds',side_effect=tighten):
            result=search._refine_decision(proposal,-1.,0.,10.,lambda:False)
        self.assertEqual(result,(False,True,True,False))
        self.assertEqual(search.stats['decision_refined_current'],1)

    def test_shared_entries_cancel_across_vehicle_swap(self):
        search,_,old,new=self.fixture()
        search.current={1:old,2:new}
        proposal={1:new,2:old}
        self.assertEqual(search._decision_terms(proposal),[])
        with patch('sandwich_search.time.monotonic',return_value=1.), \
             patch.object(search,'_refine_bounds') as refine:
            self.assertIsNone(search._refine_decision(proposal,-1.,0.,10.,lambda:False))
            refine.assert_not_called()

    def test_resolved_decisions_and_unearned_or_spent_credit_skip_search(self):
        for reason in ('resolved','time','share','cancelled'):
            search,proposal,old,new=self.fixture()
            clock=1.
            if reason=='resolved':
                new.lower=20.
            elif reason=='time':
                clock=0.
            elif reason=='share':
                search.stats['bound_seconds']=1.
            with patch('sandwich_search.time.monotonic',return_value=clock), \
                 patch.object(search,'_refine_bounds') as refine:
                result=search._refine_decision(proposal,-1.,0.,10.,lambda:reason=='cancelled')
                self.assertIsNone(result)
                refine.assert_not_called()

    def test_committed_flip_uses_one_draw_and_rejects_proposal(self):
        search,proposal,old,new=self.fixture()
        search.elapsed=1.  # Earned search time from an earlier call.
        def tighten(entry,*args):
            entry.upper=4.
        with patch.object(search,'_proposal',return_value=(proposal,{1})), \
             patch.object(search,'_visit'), patch.object(search,'_record'), \
             patch.object(search,'_trim_cache'), patch.object(search,'_refine_current'), \
             patch.object(search,'_refine_bounds',side_effect=tighten), \
             patch.object(search.rng,'random',return_value=.5) as draw:
            search.advance(1,max_steps=1)
        self.assertEqual(draw.call_count,1)
        self.assertIs(search.current[1],old)
        self.assertEqual(search.stats['decision_committed_flips'],1)
        self.assertEqual(search.stats['decision_flip_to_reject'],1)
        self.assertEqual(search.stats['decision_committed_upper_flips'],1)
        self.assertEqual(search.stats['decision_committed_lower_flips'],0)

    def test_interrupted_refinement_does_not_count_as_committed_flip(self):
        search,proposal,old,new=self.fixture()
        search.elapsed=1.
        cancelled=[False]
        def tighten(entry,*args):
            entry.upper=4.
            cancelled[0]=True
        with patch.object(search,'_proposal',return_value=(proposal,{1})), \
             patch.object(search,'_visit'), patch.object(search,'_record'), \
             patch.object(search,'_trim_cache'), \
             patch.object(search,'_refine_bounds',side_effect=tighten), \
             patch.object(search.rng,'random',return_value=.5):
            search.advance(1,max_steps=1,stop_callback=lambda:cancelled[0])
        self.assertIs(search.current[1],old)
        self.assertEqual(search.stats['decision_committed_flips'],0)
        self.assertEqual(search.stats['decision_aborted'],1)
        self.assertEqual(new.upper,4.)

    def test_focus_validation(self):
        with self.assertRaises(ValueError):
            SandwichSearch(instance({1:(1,1,1)},{1:10}),bound_focus='invalid')


if __name__=='__main__':
    unittest.main()
