import itertools
import unittest
from fractions import Fraction
import numpy as np
from scipy.sparse import csr_matrix
from packing_bound_candidates import (group_dp, fs_map, lift, cover_scales,
    optimize_axis, separate_products, certified_lp, exact_volume_upper, normalize,
    ccm1_scales, DEFAULT_FAMILIES)


class CandidateValidityTests(unittest.TestCase):
    def patterns(self,C,s,groups):
        return [tuple(j for j in pattern if j>=0)
                for pattern in itertools.product(*[[-1,*g] for g in groups])
                if sum(s[j] for j in pattern if j>=0)<=C]

    def test_ccm1_all_small_fixed_instances_and_patterns(self):
        # Exhaust all multisets of four physical items and all feasible subsets.
        for C in range(1,11):
            for s in itertools.combinations_with_replacement(range(1,C+1),4):
                groups=[[i] for i in range(4)]
                patterns=self.patterns(C,s,groups)
                for w,b,label in ccm1_scales(C,s,groups):
                    self.assertLessEqual(max(sum(int(w[j]) for j in pat) for pat in patterns),b,(C,s,label))

    def test_ccm1_rotations_against_all_group_patterns(self):
        rng=np.random.default_rng(641)
        for C in range(1,21):
            for _ in range(20):
                s=rng.integers(1,C+1,12)
                groups=[np.arange(3*i,3*i+3) for i in range(4)]
                patterns=self.patterns(C,s,groups)
                for w,b,label in ccm1_scales(C,s,groups):
                    exact=max(sum(int(w[j]) for j in pat) for pat in patterns)
                    self.assertLessEqual(exact,b,(C,s,label))
                    self.assertEqual(group_dp(C,s,w,groups)[C],exact)

    def test_ccm1_cardinality_and_rotation_multiplicity(self):
        # Three medium physical items, one of which offers duplicate rotations.
        # At k=3, M(10)=3; a length-8 item leaves room for zero medium items.
        s=[3,3,3,3,8];groups=[[0,1],[2],[3],[4]]
        w,b,_=next(v for v in ccm1_scales(10,s,groups) if v[2]=='CCM1:3')
        self.assertEqual((w.tolist(),b),([1,1,1,1,3],3))
        # A physical item with both big and medium alternatives is still safe.
        s=[3,8,4,7,5,10];groups=[[0,1],[2,3],[4,5]]
        for w,b,_ in ccm1_scales(10,s,groups):
            self.assertLessEqual(max(sum(int(w[j]) for j in p) for p in self.patterns(10,s,groups)),b)
        self.assertEqual(ccm1_scales(1,[1,1],[[0],[1]]),[])
        self.assertEqual(ccm1_scales(9,[5,6,9],[[0],[1],[2]]),[])
        with self.assertRaises(ValueError):ccm1_scales(9,[10],[[0]])

    def test_ccm1_products_preserve_a_known_3d_packing(self):
        import packing_bounds as pb
        from packing_bound_stack import build
        pb._dependencies()
        C=(9,8,7);pieces=[(4,8,7),(5,3,7),(5,5,2),(5,5,5)]
        for rotate in (False,True):
            items=[(tuple(reversed(d)) if rotate else d,i+1) for i,d in enumerate(pieces)]
            _,_,owners,dims,_=pb.box_rows(C,items,rotate)
            y=np.array([int(tuple(d)==pieces[int(i)]) for i,d in zip(owners,dims)])
            groups=[np.flatnonzero(owners==i) for i in range(len(items))]
            pools=[ccm1_scales(c,dims[:,k],groups) for k,c in enumerate(C)]
            for factors in itertools.product(*pools):
                w=np.prod([v[0] for v in factors],axis=0)
                self.assertLessEqual(int(w@y),__import__('math').prod(v[1] for v in factors))
            _,A,b,meta=build(C,items,rotate,'enhanced',candidate_families=DEFAULT_FAMILIES+('ccm1',))
            self.assertTrue(np.all(A@y<=b))
            self.assertEqual(meta['candidates']['stages'][-1]['family'],'ccm1')

    def test_ccm1_can_add_a_scale_beyond_unbounded_axis_tightening(self):
        from packing_bound_stack import axis
        s=np.array([17,4,14,12,5,16,2,19]);groups=[[i] for i in range(len(s))]
        w,b,_=next(v for v in ccm1_scales(20,s,groups) if v[2]=='CCM1:1')
        self.assertEqual((w.tolist(),b),([2,1,1,1,1,2,1,3],3))
        old=axis(20,s,'rounding',True)
        self.assertFalse(any(np.all(u*b>=w*d) for u,d,_ in old))

    def test_group_lifting_and_covers_exhaustive(self):
        rng=np.random.default_rng(427)
        for C in range(3,13):
            for _ in range(5):
                s=rng.integers(1,C+1,8);groups=[np.arange(2*i,2*i+2) for i in range(4)]
                patterns=self.patterns(C,s,groups)
                scales=cover_scales(C,s,groups,[4,3,2,1])
                for k in (0,1,2,4,20,40):
                    seed=fs_map(C,s,k)
                    scales.append(seed)
                    for order in (range(4),range(3,-1,-1)):
                        v=lift(C,s,seed,groups,list(order),'test')
                        if v:scales.append(v)
                for w,b,_ in scales:
                    self.assertLessEqual(max(sum(int(w[j]) for j in pat) for pat in patterns),b)
                    value,pat=group_dp(C,s,w,groups,witness=True)
                    self.assertEqual(value,max(sum(int(w[j]) for j in q) for q in patterns))
                    self.assertIn(tuple(sorted(pat)),[tuple(sorted(q)) for q in patterns])

    def test_slp_repair_valid_even_with_one_separation_round(self):
        C=7;s=np.array([2,5,3,6,4,1]);groups=[np.array([0,1]),np.array([2,3]),np.array([4,5])]
        for rounds in (1,16):
            w,b,_=optimize_axis(C,s,groups,np.array([1.,2.,5.,3.,7.,4.]),rounds)
            self.assertLessEqual(max(sum(int(w[j]) for j in pat) for pat in self.patterns(C,s,groups)),b)

    def test_product_arithmetic_before_conversion(self):
        # Large intermediates reduce safely; unrelated oversized rows fail closed.
        w,b,_=normalize([2**70,2**69],2**70,'large')
        self.assertEqual((w.tolist(),b),([2,1],2))
        with self.assertRaises(ValueError):normalize([2**60+1,1],2**60,'large')

    def test_exact_lp_certificate_against_enumeration(self):
        A=csr_matrix([[2,2,3],[1,1,0]]);b=np.array([4,1]);p=np.array([5.,6.,8.])
        ub,y,cert=certified_lp(p,A,b)
        best=max(np.dot(p,x) for x in itertools.product((0,1),repeat=3) if np.all(A@x<=b))
        self.assertGreaterEqual(ub,best)
        lam={r:Fraction(n,d) for r,n,d in cert['multipliers']}
        z=[Fraction(v) for v in p];value=sum(lam.values(),Fraction(0))
        for r,l in lam.items():
            for j in range(3):z[j]-=l*int(A[r,j])/int(b[r])
        self.assertEqual(ub,value+sum(max(Fraction(0),v) for v in z))

    def test_exact_volume_zero_profit_and_empty(self):
        self.assertEqual(exact_volume_upper((2,2,2),[])[0],0)
        self.assertEqual(exact_volume_upper((2,2,2),[((2,2,2),0),((1,2,2),3),((1,2,2),4)])[0],7)

if __name__=='__main__':unittest.main()
