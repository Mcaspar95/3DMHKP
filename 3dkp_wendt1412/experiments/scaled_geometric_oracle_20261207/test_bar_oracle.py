"""Independent exactness tests for the two-axis placement decomposition."""
import itertools,random,time,unittest
from unittest.mock import patch
import test_exact_changes
from test_exact_changes import fits
import numpy as np
from packing_bar_oracle import packing_oracle,occupancy_rows,_schedule
from packing_geometry import validate_packing

class BarOracleTests(unittest.TestCase):
 def test_exhaustive_small_shape_multisets(self):
  shapes=list(itertools.product((1,2),repeat=3));count=0
  for C in ((3,3,2),(4,3,2)):
   for boxes in itertools.combinations_with_replacement(shapes,3):
    for rotate in (False,True):
     p=dict(container=C,items=[(d,1) for d in boxes],allow_rotations=rotate);expected=fits(boxes,C,rotate)
     for lazy,scales in ((False,False),(True,False),(True,True)):
      z=packing_oracle(p,list(range(len(boxes))),2,lazy=lazy,scale_maps=scales)
      self.assertEqual(z['status'],'FEASIBLE' if expected else 'INFEASIBLE',(p,lazy,scales,z))
      if expected:self.assertEqual(validate_packing(p,z['packing']),len(boxes))
      else:self.assertFalse(fits([boxes[i] for i in z['core']],C,rotate))
     count+=1
  print('Exhaustive cases per bar configuration:',count,flush=True)
 def test_random_instances_and_type_relabeling(self):
  rng=random.Random(78121)
  cases=[((4,4,2),[(1,2,2),(2,1,2),(2,2,1)]),((2,2,4),[(2,2,1)]*4),((3,3,3),[(2,2,2)]*2)]
  for _ in range(70):cases.append((tuple(rng.randrange(2,5) for _ in range(3)),[tuple(rng.randrange(1,4) for _ in range(3)) for _ in range(rng.randrange(1,5))]))
  for C,boxes in cases:
   for rot in (False,True):
    p=dict(container=C,items=[(d,i+1) for i,d in enumerate(boxes)],allow_rotations=rot);expected=fits(boxes,C,rot)
    z=packing_oracle(p,list(reversed(range(len(boxes)))),3)
    self.assertEqual(z['status'],'FEASIBLE' if expected else 'INFEASIBLE',(p,z))
    if expected:self.assertEqual(validate_packing(p,z['packing']),sum(range(1,len(boxes)+1)))
  print('Additional exhaustive comparisons:',2*len(cases),flush=True)
 def test_occupancy_pruning_preserves_bounded_integer_assignments(self):
  rng=random.Random(336)
  for _ in range(12):
   lo=np.array([[rng.randrange(4),rng.randrange(4)] for j in range(5)]);hi=lo+np.array([[rng.randrange(1,4),rng.randrange(1,4)] for j in range(5)])
   full={tuple(np.flatnonzero(np.all((lo<=p)&(p<hi),axis=1))) for p in itertools.product(*[sorted(set(lo[:,a])) for a in range(2)])}
   kept,meta=occupancy_rows(lo,hi,time.perf_counter()+2);self.assertIsNotNone(kept)
   w=[rng.randrange(1,5) for j in range(5)]
   for q in itertools.product(range(3),repeat=5):
    self.assertEqual(all(sum(w[j]*q[j] for j in row)<=5 for row in full),all(sum(w[j]*q[j] for j in row)<=5 for row in kept))
 def test_vertical_core_excludes_layout_only(self):
  # The XY intersection graph is C5. Five height-2 intervals cannot realize
  # its edges within height 5, although these physical boxes pack elsewhere.
  xy=[((0,0),(3,1)),((2,0),(1,3)),((1,2),(2,1)),((0,2),(2,1)),((0,0),(1,3))]
  boxes=[(*d,2) for pos,d in xy];p=dict(container=(3,3,5),items=[(d,1) for d in boxes],allow_rotations=False)
  expanded=[(i,i,(*pos,0),boxes[i]) for i,(pos,d) in enumerate(xy)]
  z=_schedule(p,expanded,2,p['container'],time.perf_counter()+3,0)
  self.assertEqual(z['status'],'INFEASIBLE');self.assertEqual(set(z['core']),set(range(5)))
  good=[(0,(0,0,0)),(2,(0,1,0)),(3,(0,2,0)),(1,(0,0,2)),(4,(1,0,2))]
  self.assertEqual(validate_packing(p,[dict(item=i,position=pos,dimensions=boxes[i]) for i,pos in good]),5)
  out=packing_oracle(p,list(range(5)),5);self.assertEqual(out['status'],'FEASIBLE');validate_packing(p,out['packing'])
 def test_scheduling_cut_loop_and_unknown_contract(self):
  import packing_bar_oracle as module
  p=dict(container=(3,3,3),items=[((1,1,1),1)]*2,allow_rotations=False)
  real=module._schedule;calls=[]
  # A resource limit from scheduling must never yield a physical no-good.
  with patch.object(module,'_schedule',return_value=dict(status='UNKNOWN',branches=0)):
   z=packing_oracle(p,[0,1],2);self.assertEqual(z['status'],'UNKNOWN');self.assertEqual(z['core'],[])
 def test_guards_and_empty(self):
  p=dict(container=(5,5,5),items=[((2,2,2),1)]*3,allow_rotations=True)
  for kwargs in (dict(time_limit=0),dict(column_limit=0)):
   z=packing_oracle(p,[0,1,2],**kwargs);self.assertEqual(z['status'],'UNKNOWN');self.assertEqual(z['core'],[])
  self.assertEqual(packing_oracle(p,[],0)['status'],'FEASIBLE')
  lo=np.array([[0,0],[1,1]]);rows,meta=occupancy_rows(lo,lo+2,time.perf_counter()+1,byte_limit=0);self.assertIsNone(rows)
 def test_wrapper_strategy_and_fallback(self):
  import packing_cp_oracle as wrapper
  p=dict(container=(5,5,5),items=[((2,2,2),1)]*3,allow_rotations=True)
  unknown=dict(status='UNKNOWN',packing=None,core=[])
  with patch('packing_geometry.greedy_packing',return_value=[]),patch('packing_cp_oracle_legacy.packing_oracle',return_value=unknown),patch('packing_placement_oracle.packing_oracle',return_value=dict(unknown,reason='complete placement count exceeds guard')),patch('packing_bar_oracle.packing_oracle',return_value=dict(unknown,reason='bar column guard')) as bar,patch('packing_mim_oracle.packing_oracle',return_value=unknown) as mim:
   z=wrapper.packing_oracle(p,[0,1,2],3,large_placement_strategy='bar');bar.assert_called_once();mim.assert_called_once();self.assertEqual(z['core'],[])
  with self.assertRaises(ValueError):wrapper.packing_oracle(p,[0],1,large_placement_strategy='bad')
if __name__=='__main__':unittest.main(verbosity=2)
