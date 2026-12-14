import itertools,random,unittest,time
from unittest.mock import patch
import test_exact_changes
from test_decomposed_regression import brute,instance
from test_exact_changes import fits
from packing_cp_oracle import _contract_container,_strong_oracle
from decomposed_archive.api import prepare
from decomposed_archive.exact import solve_exact,_cached_selection,_shape_groups,validate_packing

class OracleResolutionTests(unittest.TestCase):
 def test_type_cache_relabels_rotated_copies_and_validates(self):
  p=prepare(instance((4,4,2),[((1,2,2),1),((2,1,2),9),((2,2,1),7)]))
  pack=[dict(item=0,position=[0,0,0],dimensions=[1,2,2])]
  got=_cached_selection(p,[1],[pack]);self.assertEqual(validate_packing(p,got,[1]),9)
  self.assertIsNone(_cached_selection(p,[1,2],[pack]))
  fixed=prepare(instance((4,4,2),[((1,2,2),1),((2,1,2),9)],False))
  self.assertIsNone(_cached_selection(fixed,[1],[pack]))
 def test_profit_ordered_prefixes_and_orientation_permutations(self):
  rng=random.Random(921)
  for rotate in (False,True):
   for _ in range(10):
    a=tuple(rng.randrange(1,3) for _ in range(3))
    items=[(a,rng.randrange(1,10)),(a[::-1],rng.randrange(1,10)),(a,rng.randrange(1,10)),((2,2,1),4)]
    d=instance((3,3,2),items,rotate);expected=brute(d)
    with patch('decomposed_archive.exact.greedy_packing',return_value=[]):
     result=solve_exact(d,time_limit=3,stage='volume')
    self.assertEqual((result['status'],result['lower_bound'],result['upper_bound']),('OPTIMAL',expected,expected))
    for c in result['cuts']:
     p=prepare(d);self.assertFalse(fits([p['items'][i][0] for i in c['items']],p['container'],rotate))
 def test_contraction_grouped_subset_sums_and_large_capacity_fallback(self):
  choices={0:[(2,1,1),(3,1,1)],1:[(2,1,1)]}
  self.assertEqual(_contract_container(choices,(6,3,3)),(5,2,2))
  self.assertEqual(_contract_container(choices,(20001,3,3)),(20001,2,2))
 def test_reflection_and_contraction_against_grid_enumeration(self):
  rng=random.Random(611);cases=[]
  for _ in range(40):
   C=tuple(rng.randrange(2,5) for _ in range(3));a=tuple(rng.randrange(1,4) for _ in range(3))
   boxes=[a,a[::-1],tuple(rng.randrange(1,4) for _ in range(3))]
   cases.append((C,boxes))
  for C,boxes in cases:
   for rotate in (False,True):
    expected=fits(boxes,C,rotate)
    p=dict(container=C,items=[(a,1) for a in boxes],allow_rotations=rotate)
    out=_strong_oracle(p,list(range(len(boxes))),2)
    self.assertEqual(out['status'],'FEASIBLE' if expected else 'INFEASIBLE',(p,out))
    if expected:validate_packing(p,out['packing'])
  print('Additional exhaustive reflection/compaction cases:',len(cases)*2)
if __name__=='__main__':unittest.main()
