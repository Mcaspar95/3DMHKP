import itertools,random,time,unittest
from functools import lru_cache
from unittest.mock import patch
from packing_decomposed.api import prepare
from packing_decomposed.exact import solve_exact,packing_oracle,validate_packing,orientations


def instance(C,items,rotate=True):
 return dict(container=list(C),allow_rotations=rotate,
             items=[dict(dimensions=list(a),profit=p) for a,p in items])


def brute(instance_data):
 """Independent exhaustive unit-grid occupancy DP, for tiny integer instances."""
 payload=prepare(instance_data);C=payload['container'];patterns=[]
 for a,p in payload['items']:
  masks=set()
  for o in orientations(a,C,payload['allow_rotations']):
   for pos in itertools.product(*(range(C[k]-o[k]+1) for k in range(3))):
    mask=0
    for offset in itertools.product(*(range(v) for v in o)):
     x,y,z=(pos[k]+offset[k] for k in range(3))
     mask|=1<<(x+C[0]*(y+C[1]*z))
    masks.add(mask)
  patterns.append((int(p),masks))
 @lru_cache(None)
 def dp(i,occupied):
  if i==len(patterns):return 0
  p,masks=patterns[i]
  return max([dp(i+1,occupied)]+[p+dp(i+1,occupied|m) for m in masks if not m&occupied])
 return dp(0,0)


class ExactTests(unittest.TestCase):
 def test_unknown_partial_packing_improves_incumbent_without_cut(self):
  data=instance((4,4,1),[((2,2,1),4)]*3+[((3,1,1),3)])
  pack=[dict(item=i,position=list(pos),dimensions=[2,2,1]) for i,pos in enumerate([(0,0,0),(2,0,0),(0,2,0)])]
  with patch('packing_decomposed.exact.greedy_packing',return_value=[]),patch('packing_decomposed.exact.packing_oracle',return_value=dict(status='UNKNOWN',packing=None,core=[],incumbent=pack)):
   result=solve_exact(data,time_limit=.5,stage='volume')
  self.assertEqual(result['lower_bound'],12)
  self.assertGreaterEqual(result['upper_bound'],12)
  self.assertEqual(result['stats']['infeasibility_cuts'],0)
 def test_direct_enhanced_builder_without_benchmark_patch(self):
  data=instance((4,4,1),[((2,2,1),4)]*3+[((3,1,1),3)])
  r=solve_exact(data,time_limit=5,stage='enhanced')
  self.assertEqual((r['status'],r['lower_bound'],r['upper_bound']),('OPTIMAL',12,12))
  self.assertIn('candidates',r['stats']['bound_metadata'])
 def test_full_stack_needs_and_learns_geometric_cut(self):
  data=instance((4,4,1),[((2,2,1),4)]*3+[((3,1,1),3)])
  r=solve_exact(data,time_limit=10)
  self.assertEqual((r['status'],r['lower_bound'],r['upper_bound']),('OPTIMAL',12,12))
  self.assertGreater(r['stats']['infeasibility_cuts'],0)
  self.assertEqual(validate_packing(prepare(data),r['packing']),12)
  for cut in r['cuts']:
   subset=instance((4,4,1),[(tuple(data['items'][i]['dimensions']),1) for i in cut['items']])
   self.assertLess(brute(subset),len(cut['items']))
 def test_rotation_oracle_and_core(self):
  for rotate in (False,True):
   data=instance((3,2,1),[((2,1,1),1)]*3,rotate)
   r=packing_oracle(prepare(data),range(3),5)
   self.assertEqual(r['status'],'FEASIBLE' if rotate else 'INFEASIBLE')
   if not rotate:self.assertTrue(r['core'])
 def test_exact_matches_independent_grid_search(self):
  rng=random.Random(20261121)
  for rotate in (False,True):
   for _ in range(6):
    C=(3,3,2)
    items=[(tuple(rng.randint(1,2) for _ in range(3)),rng.randint(1,9)) for i in range(4)]
    data=instance(C,items,rotate)
    expected=brute(data)
    for stage in ('volume','full'):
     result=solve_exact(data,time_limit=5,stage=stage)
     self.assertEqual(result['status'],'OPTIMAL')
     self.assertEqual(result['lower_bound'],expected,(data,result))
     self.assertEqual(result['upper_bound'],expected)
 def test_unknown_does_not_cut(self):
  data=instance((4,4,1),[((2,2,1),4)]*3+[((3,1,1),3)])
  def unknown(*args,**kwargs):
   time.sleep(.005);return dict(status='UNKNOWN',packing=None,core=[])
  with patch('packing_decomposed.exact.packing_oracle',side_effect=unknown):
   r=solve_exact(data,time_limit=.15)
  self.assertEqual(r['stats']['infeasibility_cuts'],0)
  self.assertNotEqual(r['status'],'OPTIMAL')
  self.assertLessEqual(r['lower_bound'],12);self.assertGreaterEqual(r['upper_bound'],12)
 def test_unknown_master_cannot_supply_default_zero_bound(self):
  from ortools.sat.python import cp_model
  data=instance((4,4,1),[((2,2,1),4)]*3+[((3,1,1),3)])
  def unknown(*args,**kwargs):
   time.sleep(.005);return cp_model.UNKNOWN
  with patch.object(cp_model.CpSolver,'solve',side_effect=unknown):
   result=solve_exact(data,time_limit=.1)
  self.assertEqual(result['upper_bound'],15)
  self.assertEqual(result['lower_bound'],12)
  self.assertNotEqual(result['status'],'OPTIMAL')
 def test_validator_rejects_invalid_incumbent(self):
  data=instance((4,4,4),[((2,2,2),1)]*2)
  pack=[dict(item=i,position=[0,0,0],dimensions=[2,2,2]) for i in range(2)]
  with self.assertRaises(ValueError):solve_exact(data,warm_start=pack)
 def test_exact_input_validation_and_empty(self):
  with self.assertRaises(ValueError):solve_exact(instance((3,3,3),[((1,1,1),1.5)]))
  with self.assertRaises(ValueError):solve_exact(dict(container=[3,3],items=[]))
  r=solve_exact(instance((3,3,3),[]));self.assertEqual(r['status'],'OPTIMAL')
  self.assertEqual(r['lower_bound'],0)
 def test_core_rechecked_without_anchor(self):
  data=instance((3,3,3),[((1,1,1),1),((2,2,2),8),((2,2,2),8)])
  payload=prepare(data);result=packing_oracle(payload,[0,1,2],5)
  self.assertEqual(result['status'],'INFEASIBLE')
  core=result['core'];again=packing_oracle(payload,core,5)
  self.assertEqual(again['status'],'INFEASIBLE')

if __name__=='__main__':unittest.main()
