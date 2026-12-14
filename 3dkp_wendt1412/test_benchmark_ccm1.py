"""Check that benchmark checkpoints faithfully replay production separation."""
import unittest
import numpy as np
import packing_bounds as pb
from packing_bound_stack import build
from packing_bound_candidates import DEFAULT_FAMILIES, strengthen
from benchmark_ccm1 import run_families


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_and_continuation_match_production(self):
        pb._dependencies()
        C=(8,7,6)
        items=[(d,p) for d,p in zip([(5,3,2),(4,4,3),(3,3,5),(2,6,4),(3,5,3),(6,2,3)], [11,9,13,7,15,12])]
        p,A,b,_=build(C,items,True,'full')
        _,_,owners,dims,_=pb.box_rows(C,items,True)
        prefix,rhs,meta,state=run_families(C,items,owners,dims,p,A,b,DEFAULT_FAMILIES)
        original_y=state[1].copy()
        original_pools=[[(w.copy(),cap,label) for w,cap,label in pool] for pool in state[0]]
        for tail in ('ccm1','continue'):
            actual,actual_rhs,actual_meta,_=run_families(C,items,owners,dims,p,prefix,rhs,(tail,),state=state)
            expected,expected_rhs,expected_meta=strengthen(C,items,owners,dims,p,A,b,families=DEFAULT_FAMILIES+(tail,))
            self.assertEqual(actual.shape,expected.shape)
            self.assertEqual((actual!=expected).nnz,0)
            np.testing.assert_array_equal(actual_rhs,expected_rhs)
            self.assertEqual(actual_meta['exact_lp_upper'],expected_meta['exact_lp_upper'])
            self.assertEqual(actual_meta['root_lp_certificate'],expected_meta['root_lp_certificate'])
            np.testing.assert_array_equal(state[1],original_y)
            for pool,original in zip(state[0],original_pools):
                self.assertEqual(len(pool),len(original))
                for (w,cap,label),(old,old_cap,old_label) in zip(pool,original):
                    np.testing.assert_array_equal(w,old)
                    self.assertEqual((cap,label),(old_cap,old_label))


if __name__=='__main__':unittest.main()
