from pathlib import Path
import sys,importlib.util,sysconfig,itertools,random,unittest,os,json
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'snapshots/after'));os.environ['PACKING_BOUNDS_BACKEND']='native'
p=R/'engines/after'/('_native_bounds'+sysconfig.get_config_var('EXT_SUFFIX'))
spec=importlib.util.spec_from_file_location('_native_bounds',p);core=importlib.util.module_from_spec(spec);sys.modules['_native_bounds']=core;spec.loader.exec_module(core)
import native_packing_bounds
from packing_cp_utils import compact_rows
from packing_cp_oracle import packing_oracle,normal_values,_strong_oracle
from packing_geometry import validate_packing


def fits(items,C,rotate):
 def place(i,placed):
  if i==len(items):return True
  for d in sorted(set(itertools.permutations(items[i])) if rotate else {tuple(items[i])}):
   for pos in itertools.product(*(range(c-s+1) for c,s in zip(C,d))):
    if all(any(pos[k]+d[k]<=q[k] or q[k]+s[k]<=pos[k] for k in range(3)) for q,s in placed):
     if place(i+1,placed+[(pos,d)]):return True
  return False
 return place(0,[])


class ExactChanges(unittest.TestCase):
 def test_integer_row_equivalence_all_group_assignments(self):
  rng=random.Random(286)
  for trial in range(20):
   owners=np.repeat(np.arange(4),2);raw=np.array([[rng.randrange(7) for _ in owners] for _ in range(15)],dtype=np.int64)
   caps=np.array([rng.randrange(1,15) for _ in raw]);raw=np.vstack([raw,raw[0]*3,raw[0]*5]);caps=np.r_[caps,caps[0]*3,caps[0]*5+2]
   A=csr_matrix(raw);out,b,stats=compact_rows(A,caps,owners)
   with patch('packing_bounds_backend.native_enabled',return_value=False):pyA,pyb,pystats=compact_rows(A,caps,owners)
   self.assertEqual(stats,pystats);np.testing.assert_array_equal(out.toarray(),pyA.toarray());np.testing.assert_array_equal(b,pyb)
   for choices in itertools.product((-1,0,1),repeat=4):
    y=np.zeros(8,dtype=np.int64)
    for i,c in enumerate(choices):
     if c>=0:y[2*i+c]=1
    self.assertEqual(bool(np.all(raw@y<=caps)),bool(np.all(out@y<=b)),trial)
 def test_bad_rows_rejected(self):
  for value in [-1,0.5,float('nan'),2**53]:
   with self.assertRaises((ValueError,RuntimeError)):compact_rows(csr_matrix([[value,1]]),np.array([2]),np.array([0,1]))
 def test_normal_values_do_not_reuse_an_item(self):
  self.assertEqual(normal_values({0:[(1,1,1)],1:[(2,1,1),(3,1,1)]},0,0,8),[0,2,3])
  self.assertIsNone(normal_values({},0,0,20001))
 def test_oracle_against_exhaustive_geometry(self):
  rng=random.Random(718);checked=0
  cases=[([(2,2,2),(2,2,2)],(3,3,3)), ([(1,2,2)]*3,(3,2,2)), ([(2,1,1),(1,2,1),(1,1,2)],(2,2,2))]
  cases += [([tuple(rng.randrange(1,4) for _ in range(3)) for _ in range(rng.randrange(1,5))],(3,2,2)) for _ in range(60)]
  for items,C in cases:
   for rotate in [False,True]:
    payload=dict(container=C,items=[(d,1) for d in items],allow_rotations=rotate)
    answer=fits(items,C,rotate);strong=_strong_oracle(payload,list(range(len(items))),time_limit=2)
    self.assertEqual(strong['status'],'FEASIBLE' if answer else 'INFEASIBLE')
    r=packing_oracle(payload,list(range(len(items))),time_limit=2)
    self.assertEqual(r['status'],'FEASIBLE' if answer else 'INFEASIBLE',(items,C,rotate,r))
    if answer:self.assertEqual(validate_packing(payload,r['packing']),len(items))
    else:self.assertFalse(fits([items[i] for i in r['core']],C,rotate))
    checked+=1
  print('Independent exhaustive oracle cases:',checked)
 def test_unknown_has_no_core(self):
  payload=dict(container=(3,3,3),items=[((2,2,2),1)]*2,allow_rotations=True)
  r=packing_oracle(payload,[0,1],time_limit=0)
  self.assertEqual(r['status'],'UNKNOWN');self.assertEqual(r['core'],[])

if __name__=='__main__':unittest.main()
