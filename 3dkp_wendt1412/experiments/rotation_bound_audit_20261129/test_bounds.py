import itertools
import math
import unittest
from functools import lru_cache
import numpy as np
from bounds import fs_map, group_dp, lift, maps, rows_from_maps, solve, volume_ip

@lru_cache(None)
def patterns(C, minimum=1):
    return ((),) + tuple((s,)+tail for s in range(minimum,C+1)
                        for tail in patterns(C-s,s))

class ValidityTests(unittest.TestCase):
    def test_fs_all_small_integer_patterns(self):
        for C in range(1,13):
            for k in range(21):
                w,b=fs_map(C,range(1,C+1),k)
                self.assertLessEqual(max(sum(int(w[s-1]) for s in pat)
                                         for pat in patterns(C)),b,(C,k))

    def test_group_lifting_exhaustive_patterns(self):
        rng=np.random.default_rng(817)
        for _ in range(50):
            C=int(rng.integers(2,15)); n=4
            lengths=rng.integers(1,C+1,size=n*3)
            groups=[np.arange(3*i,3*i+3) for i in range(n)]
            w,b=fs_map(C,lengths,int(rng.integers(0,21)))
            w,b=lift(C,lengths,w,b,groups,rng.permutation(n))
            loads=[]
            for choices in itertools.product(*[[-1,*g] for g in groups]):
                js=[j for j in choices if j>=0]
                if sum(lengths[js])<=C:
                    loads.append(sum(w[js]))
                    self.assertLessEqual(sum(w[js]),b)
            self.assertEqual(max(loads),group_dp(C,lengths,w,groups)[C])

    def test_rotated_feasible_partition_survives_products(self):
        C=(9,8,7)
        actual=[(4,8,7),(5,3,7),(5,5,2),(5,5,5)]
        items=[(tuple(reversed(d)),i+1) for i,d in enumerate(actual)]
        dims=[]; owners=[]
        for i,(d,p) in enumerate(items):
            for o in sorted(set(itertools.permutations(d))):
                if all(s<=c for s,c in zip(o,C)):
                    dims.append(o); owners.append(i)
        dims=np.array(dims); owners=np.array(owners)
        axes,_=maps(C,items,owners,dims,lifted=True)
        rows=rows_from_maps(C,items,owners,dims,axes)
        y=np.zeros(len(owners),dtype=np.int64)
        for i,d in enumerate(actual):
            y[next(j for j in range(len(owners)) if owners[j]==i and tuple(dims[j])==d)]=1
        self.assertTrue(all(int(w@y)<=b for w,b in rows))

    def test_geometric_bound_strictly_below_volume(self):
        C=(10,10,10); items=[((6,6,6),1)]*4
        owners=np.arange(4); dims=np.array([d for d,p in items])
        axes,_=maps(C,items,owners,dims,lifted=True)
        rows=rows_from_maps(C,items,owners,dims,axes)
        self.assertEqual(volume_ip(C,items),4)
        result=solve(items,owners,rows,4,seconds=1)
        self.assertEqual(result['upper_bound'],1)
        self.assertEqual(result['lp_upper_bound'],1)

    def test_volume_dp_against_enumeration(self):
        items=[((2,2,2),9),((2,2,1),6),((1,3,2),5),((3,2,2),15)]
        C=(3,3,3)
        expected=max(sum(p*x for (_,p),x in zip(items,xs)) for xs in itertools.product((0,1),repeat=4)
                     if sum(math.prod(d)*x for (d,_),x in zip(items,xs))<=math.prod(C))
        self.assertEqual(volume_ip(C,items),expected)

if __name__=='__main__':unittest.main()
