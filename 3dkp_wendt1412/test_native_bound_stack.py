"""Differential and independent validity checks for the native engine."""
import itertools,random,sys,unittest,math
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.sparse import csr_matrix
from unittest.mock import patch
import packing_bounds as pb
import packing_bound_stack as ps
import packing_bound_candidates as pc
import native_packing_bounds as nb
N=nb.core
def python_reference(fn,*args,**kwargs):
 with patch.dict('os.environ', {'PACKING_BOUNDS_BACKEND':'python'}):
  return fn(*args,**kwargs)
pb._dependencies()
def arrays(pool):return [(tuple(map(int,w)),int(b)) for w,b,*_ in pool]
def pats(C,s,g):
 return [tuple(j for j in q if j>=0) for q in itertools.product(*[[-1,*x] for x in g]) if sum(s[j] for j in q if j>=0)<=C]
class NativeTests(unittest.TestCase):
 def test_axis_exhaustive(self):
  for C in range(1,13):
   for s in [list(range(1,C+1)),list(range(1,C+1,2)),[C]]:
    for family in ['threshold','floor','rounding']:
     for data in [False,True]:self.assertEqual(arrays(ps.axis(C,np.array(s),family,data)),arrays(N.axis(C,s,family,data)))
 def test_group_patterns_lifting_covers(self):
  rng=random.Random(8227)
  for C in range(2,17):
   for _ in range(8):
    s=[rng.randint(1,C) for _ in range(8)];g=[[0,1],[2,3],[4,5],[6,7]];patterns=pats(C,s,g)
    native=N.cover_scales(C,s,g,[4,3,2,1]);self.assertEqual(arrays(native),arrays(pc.cover_scales(C,np.array(s),g,[4,3,2,1])))
    for k in [0,1,2,4,20,40]:
     seed=N.fs_map(C,s,k);self.assertEqual(arrays([seed]),arrays([pc.fs_map(C,s,k)]));native.append(seed)
     for order in [list(range(4)),list(range(3,-1,-1))]:
      v=N.lift(C,s,seed,g,order,'test');u=pc.lift(C,np.array(s),seed,g,order,'test')
      self.assertEqual(v is None,u is None)
      if v is not None:self.assertEqual(arrays([v]),arrays([u]));native.append(v)
    for w,b,*_ in native:
     optimum=max(sum(int(w[j]) for j in q) for q in patterns)
     self.assertLessEqual(optimum,b)
     a,pat=N.group_dp(C,s,w,g,-1,True);ref,patref=pc.group_dp(C,s,w,g,witness=True)
     self.assertEqual((a,pat),(ref,patref));self.assertEqual(a,optimum)
 def test_ccm_exhaustive(self):
  for C in range(1,11):
   for s in itertools.combinations_with_replacement(range(1,C+1),4):
    g=[[i] for i in range(4)];pool=N.ccm1_scales(C,s,g)
    self.assertEqual(arrays(pool),arrays(pc.ccm1_scales(C,s,g)))
    for w,b,*_ in pool:self.assertLessEqual(max(sum(int(w[j]) for j in q) for q in pats(C,s,g)),b)
 def test_slp_quantized_repair(self):
  s=[2,5,3,6,4,1];g=[[0,1],[2,3],[4,5]];obj=[1.,2.,5.,3.,7.,4.]
  for rounds in [1,16]:
   w,b,*_=N.optimize_axis(7,s,g,obj,rounds)
   self.assertLessEqual(max(sum(int(w[j]) for j in q) for q in pats(7,s,g)),b)
   self.assertEqual(arrays([(w,b)]),arrays([pc.optimize_axis(7,np.array(s),g,np.array(obj),rounds)]))
 def test_exact_large_arithmetic_and_rejections(self):
  self.assertEqual(arrays([N.normalize([2**100,2**99],2**100,'large')]),[(((2,1)),2)])
  for w,b in [([2**60+1,1],2**60),([-1,1],2),([2**53,1],2**53-1)]:
   with self.assertRaises(ValueError):N.normalize(w,b,'bad')
  with self.assertRaises(ValueError):N.group_dp(5,[6],[1],[[0]])
  with self.assertRaises(ValueError):N.ccm1_scales(5,[0],[[0]])
  A=csr_matrix([[.5,1]])
  with self.assertRaises(ValueError):nb.certified_lp([1,1],A,[1])
 def test_certificates_exhaustive(self):
  rng=np.random.default_rng(625)
  for n in range(1,7):
   for _ in range(5):
    A=csr_matrix(rng.integers(0,20,(8,n)));b=rng.integers(1,30,8);p=rng.integers(0,60,n).astype(float)
    ub,y,c=nb.certified_lp(p,A,b);ref,_,rc=python_reference(pc.certified_lp,p,A,b)
    self.assertEqual(ub,ref)
    val=sum((Fraction(num,den) for r,num,den in c['multipliers']),Fraction())
    z=[Fraction(x) for x in p]
    for r,num,den in c['multipliers']:
     for j in range(n):z[j]-=Fraction(num,den)*int(A[r,j])/int(b[r])
    self.assertEqual(ub,val+sum(max(0,x) for x in z))
    optimum=max(sum(p[j]*x[j] for j in range(n)) for x in itertools.product((0,1),repeat=n) if np.all(A@x<=b))
    self.assertGreaterEqual(ub,optimum)
 def test_volume_and_fractional_fallback(self):
  for items in [[],[((2,2,2),0),((1,2,2),3),((1,2,2),4)],[((2,2,2),2000001),((1,2,2),3000001)]]:
   self.assertEqual(nb.exact_volume_upper((2,2,2),items),python_reference(pc.exact_volume_upper,(2,2,2),items))
  rng=random.Random(437)
  for _ in range(25):
   items=[(tuple(rng.randint(1,7) for _ in range(3)),rng.randint(2_000_001,8_000_000)) for i in range(7)]
   self.assertEqual(nb.exact_volume_upper((9,8,7),items),python_reference(pc.exact_volume_upper,(9,8,7),items))
 def test_model_and_known_packing_all_families(self):
  C=(9,8,7);pieces=[(4,8,7),(5,3,7),(5,5,2),(5,5,5)];items=[(d,i+1) for i,d in enumerate(pieces)]
  for rot in [False,True]:
   _,_,owners,dims,_=pb.box_rows(C,items,rot)
   y=np.zeros(len(owners))
   for i,d in enumerate(pieces):y[next(j for j,(o,t) in enumerate(zip(owners,dims)) if o==i and tuple(t)==d)]=1
   for stage in ps.STAGES:
    p,A,b,meta=nb.build(C,items,rot,stage,candidate_families=pc.FAMILIES)
    q,B,c,old=python_reference(ps.build,C,items,rot,stage,candidate_families=pc.FAMILIES)
    self.assertEqual(A.shape,B.shape);self.assertEqual((A!=B).nnz,0);np.testing.assert_array_equal(b,c)
    self.assertTrue(np.all(A@y<=b))
 def test_all_methods_both_modes(self):
  for rotate in [False,True]:
   payload=dict(container=(11,11,11),items=[((6,6,6),8.),((6,6,6),7.),((6,6,6),6.)],allow_rotations=rotate,excluded=0,name='test')
   for method in pb.METHODS:
    for mode in pb.MODES:
     native=nb.run_bound(payload,method,mode);ref=python_reference(pb.run_bound,payload,method,mode)
     self.assertAlmostEqual(native['upper_bound'],ref['upper_bound'],places=6,msg=(method,mode))
 def test_decimal_empty_and_timeout(self):
  for items in [[],[((6,10,10),7.5),((6,10,10),7.5)]]:
   p=dict(container=(10,10,10),items=items,allow_rotations=False,excluded=0,name='test')
   for mode in pb.MODES:
    for method in pb.METHODS:
     r=nb.run_bound(p,method,mode);s=python_reference(pb.run_bound,p,method,mode)
     self.assertAlmostEqual(r['upper_bound'],s['upper_bound'],places=6)
  p=dict(container=(10,10,10),items=[((6,6,6),i+1) for i in range(15)],allow_rotations=False,excluded=0,name='timeout')
  for mode in pb.MODES:
   r=nb.run_bound(p,'Full bound stack',mode,.001)
   self.assertGreaterEqual(r['upper_bound'],15)
 def test_public_paths_do_not_call_python_algorithms(self):
  payload=dict(container=(11,11,11),items=[((6,6,6),8.),((6,6,6),7.)],allow_rotations=True,excluded=0,name='dispatch')
  from contextlib import ExitStack
  with patch.dict('os.environ', {'PACKING_BOUNDS_BACKEND':'native'}), ExitStack() as stack:
   for module,name in [(pb,'box_rows'),(pb,'cube_rows'),(pc,'expand_pools'),(pc,'separate_products'),(pc,'_highs'),(ps,'product_rows')]:
    stack.enter_context(patch.object(module,name,side_effect=AssertionError('Python bound algorithm called')))
   for method in pb.METHODS:
    for mode in pb.MODES:
     self.assertAlmostEqual(pb.run_bound(payload,method,mode)['upper_bound'],nb.run_bound(payload,method,mode)['upper_bound'])
   p,A,b,meta=ps.build(payload['container'],payload['items'],True,'enhanced',candidate_families=pc.FAMILIES)
   self.assertEqual(pc.exact_volume_upper(payload['container'],payload['items']),nb.exact_volume_upper(payload['container'],payload['items']))
   self.assertEqual(pc.certified_lp(p,A,b)[0],nb.certified_lp(p,A,b)[0])
 def test_native_progress_has_safe_fallback(self):
  payload=dict(container=(10,10,10),items=[((6,10,10),8.),((6,10,10),8.)],allow_rotations=False,excluded=0,name='progress')
  messages=[];r=nb.run_bound(payload,'Full bound stack',progress=messages.append)
  fallback=next(m['fallback'] for m in messages if m['phase']=='solving')
  self.assertGreaterEqual(fallback['upper_bound'],r['upper_bound'])
  self.assertIsNone(fallback['model_value'])
  self.assertEqual(fallback['name'],'progress')
if __name__=='__main__':unittest.main(verbosity=2)
