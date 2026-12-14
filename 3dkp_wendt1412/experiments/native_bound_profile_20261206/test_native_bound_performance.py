"""Validity checks for persistent LPs and exact solver-only row compaction."""
import itertools
import math
import os
import unittest
from fractions import Fraction
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
import native_packing_bounds as nb

def verify(p,A,b,meta):
    cert=meta['root_lp_certificate'];z=[Fraction(float(x)) for x in p];total=Fraction()
    for row,num,den in cert['multipliers']:
        lam=Fraction(num,den)
        assert lam>=0
        total+=lam
        for k in range(A.indptr[row],A.indptr[row+1]):
            z[A.indices[k]]-=lam*int(A.data[k])/int(b[row])
    total+=sum(max(Fraction(),x) for x in z)
    assert total==Fraction(*meta['exact_lp_upper'])
    return total

class NativePerformanceTests(unittest.TestCase):
    def test_scaled_duplicates_and_original_certificate_indices(self):
        rng=np.random.default_rng(1401)
        for n in range(1,6):
            for _ in range(3):
                raw=rng.integers(0,8,(5,n));rhs=rng.integers(1,12,5)
                A=csr_matrix(np.vstack([raw,raw*7,raw*2]));b=np.tile(rhs,3)*np.repeat([1,7,2],5)
                p=rng.integers(1,20,n).astype(float);items=[((1,1,1),v) for v in p]
                with patch.dict(os.environ,PACKING_BOUNDS_REUSE_LP='1',PACKING_BOUNDS_COMPACT_LP='1'):
                    nb.core.profile_start()
                    try:B,c,meta=nb.strengthen((5,5,5),items,np.arange(n),np.ones((n,3),dtype=int),p,A,b,families=[])
                    finally:nb.core.profile_stop()
                    records=nb.core.profile_records()
                self.assertEqual((A!=B).nnz,0);np.testing.assert_array_equal(b,c)
                self.assertLessEqual(records[0]['solver_rows'],5)
                self.assertTrue(all(row<5 for row,_,_ in meta['root_lp_certificate']['multipliers']))
                bound=verify(p,B,c,meta)
                exact=max(sum(Fraction(float(p[j]))*x[j] for j in range(n)) for x in itertools.product((0,1),repeat=n) if np.all(A@x<=b))
                self.assertGreaterEqual(bound,exact)
    def test_append_only_cascade_and_integer_bound_parity(self):
        # A fixed finite fixture with multiple separation rounds.
        C=(10,10,10)
        rng=np.random.default_rng(1642)
        items=[(tuple(map(int,d)),int(p)) for d,p in zip(rng.integers(2,9,(20,3)),rng.integers(1,30,20))]
        results=[]
        for reuse,compact in [('0','0'),('1','0'),('1','1')]:
            with patch.dict(os.environ,PACKING_BOUNDS_REUSE_LP=reuse,PACKING_BOUNDS_COMPACT_LP=compact):
                nb.core.profile_start()
                try:p,A,b,meta=nb.build(C,items,True,'enhanced')
                finally:nb.core.profile_stop()
                records=nb.core.profile_records()
            bound=verify(p,A,b,meta['candidates']);results.append(math.floor(bound))
            self.assertGreater(len(records),1)
            self.assertEqual([x['solver_rows'] for x in records],sorted(x['solver_rows'] for x in records))
            self.assertGreaterEqual(bound,max(v for _,v in items))
        self.assertEqual(len(set(results)),1)
    def test_deadline_and_small_lp_allowance_keep_valid_certificate(self):
        import time
        C=(8,8,8);items=[((3,4,5),i+1) for i in range(12)]
        with patch.dict(os.environ,PACKING_BOUNDS_LP_SECONDS='0.001',PACKING_BOUNDS_REUSE_LP='1',PACKING_BOUNDS_COMPACT_LP='1'):
            p,A,b,meta=nb.build(C,items,True,'enhanced',deadline=time.perf_counter()+0.1)
            if 'candidates' in meta:
                self.assertGreaterEqual(verify(p,A,b,meta['candidates']),12)
    def test_invalid_optimization_options_rejected(self):
        for name in ['PACKING_BOUNDS_REUSE_LP','PACKING_BOUNDS_COMPACT_LP']:
            with patch.dict(os.environ,{name:'invalid'}):
                with self.assertRaises(ValueError):nb.build((3,3,3),[((2,2,2),1)],False,'enhanced')

if __name__=='__main__':unittest.main(verbosity=2)
