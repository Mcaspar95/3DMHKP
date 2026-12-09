import unittest,itertools,random,time
import test_exact_changes
from test_exact_changes import fits
from packing_placement_oracle import packing_oracle as placement,placement_domains
from packing_mim_oracle import packing_oracle as mim
from packing_geometry import validate_packing

class StrongerOracleTests(unittest.TestCase):
 def test_two_formulations_against_independent_grid_enumeration(self):
  rng=random.Random(78121);cases=[((3,3,3),[(2,2,2)]*2),((3,2,1),[(2,1,1)]*3),((4,3,2),[(2,1,2),(1,2,2),(2,2,1)])]
  for _ in range(70):cases.append((tuple(rng.randrange(2,5) for _ in range(3)),[tuple(rng.randrange(1,4) for _ in range(3)) for _ in range(rng.randrange(1,5))]))
  for C,boxes in cases:
   for rotate in (False,True):
    p=dict(container=C,items=[(d,i+1) for i,d in enumerate(boxes)],allow_rotations=rotate);expected=fits(boxes,C,rotate)
    for oracle in (placement,mim):
     result=oracle(p,list(range(len(boxes))),2)
     self.assertEqual(result['status'],'FEASIBLE' if expected else 'INFEASIBLE',(oracle.__module__,p,result))
     if expected:
      validate_packing(p,result['packing']);self.assertEqual({q['item'] for q in result['packing']},set(range(len(boxes))))
     else:self.assertFalse(fits([boxes[i] for i in result['core']],C,rotate))
  print('Independent exhaustive cases per new formulation:',2*len(cases))
 def test_exhaustive_small_shape_multisets(self):
  shapes=list(itertools.product((1,2),repeat=3));count=0
  for C in ((3,3,2),(4,3,2)):
   for boxes in itertools.combinations_with_replacement(shapes,3):
    for rotate in (False,True):
     expected=fits(boxes,C,rotate);p=dict(container=C,items=[(d,1) for d in boxes],allow_rotations=rotate)
     for oracle in (placement,mim):
      answer=oracle(p,[0,1,2],2)
      self.assertEqual(answer['status'],'FEASIBLE' if expected else 'INFEASIBLE',(oracle.__module__,p,answer))
      if expected:validate_packing(p,answer['packing'])
     count+=1
  print('Exhaustive shape-multiset cases per new formulation:',count)
 def test_clique_dominance_preserves_all_binary_assignments(self):
  from packing_placement_oracle import maximal_occupancy_rows
  rng=random.Random(236)
  for _ in range(25):
   rows={tuple(i for i in range(8) if rng.random()<.5) for j in range(20)};rows={x for x in rows if len(x)>1}
   for deadline in (time.perf_counter()-1,time.perf_counter()+2):
    kept=maximal_occupancy_rows(rows,deadline)
    for bits in itertools.product((0,1),repeat=8):
     self.assertEqual(all(sum(bits[j] for j in row)<=1 for row in rows),all(sum(bits[j] for j in row)<=1 for row in kept))
 def test_guard_does_not_prove_infeasibility(self):
  p=dict(container=(5,5,5),items=[((2,2,2),1)]*3,allow_rotations=True)
  r=placement(p,[0,1,2],1,placement_limit=1)
  self.assertEqual(r['status'],'UNKNOWN');self.assertEqual(r['core'],[])
 def test_timeout_has_no_core(self):
  p=dict(container=(3,3,3),items=[((2,2,2),1)]*2,allow_rotations=True)
  for oracle in (placement,mim):
   r=oracle(p,[0,1],0);self.assertEqual(r['status'],'UNKNOWN');self.assertEqual(r['core'],[])
 def test_empty_selection(self):
  p=dict(container=(3,3,3),items=[],allow_rotations=True)
  for oracle in (placement,mim):self.assertEqual(oracle(p,[],1)['status'],'FEASIBLE')
 def test_type_aggregation_relabels_permuted_copies(self):
  p=dict(container=(4,4,2),items=[((1,2,2),7),((2,1,2),9),((2,2,1),3)],allow_rotations=True)
  r=placement(p,[0,1,2],2);self.assertEqual(r['status'],'FEASIBLE');self.assertEqual(validate_packing(p,r['packing']),19)
 def test_deadline_during_domain_construction(self):
  p=dict(container=(5,5,5),items=[((2,2,2),1)]*3,allow_rotations=True)
  data,meta=placement_domains(p,[0,1,2],time.perf_counter()-1)
  self.assertIsNone(data);self.assertIn('time limit',meta['reason'])
if __name__=='__main__':unittest.main(verbosity=2)
