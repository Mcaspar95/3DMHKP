import itertools
import unittest
import tempfile
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
from stochastic_single_truck import SingleTruckDP,UnresolvedPacking,PackingCache

def instance(n=2,capacity=2):
 return dict(items={i:(1,1,1) for i in range(1,n+1)},vehicles={1:(capacity,1,1)},
             revenues={i:5+i for i in range(1,n+1)},weights={i:1 for i in range(1,n+1)},weight_capacity=capacity,
             costs={(i,j):abs(i-j) for i in range(n+1) for j in range(n+1) if i!=j})

class Tests(unittest.TestCase):
 def test_duplicate_requests_share_delivery_visit(self):
  dp=SingleTruckDP(instance(1,3))
  self.assertEqual(dp.solve(0)['expected_profit'],0)
  self.assertEqual(dp.solve(3)['expected_profit'],16) # 3*6 - single trip 2
  self.assertEqual(dp.solve(5)['expected_profit'],16)
 def test_independent_history_tree(self):
  ins=instance(2,2);dp=SingleTruckDP(ins)
  # Enumerate ordered accepted histories, with Fraction arithmetic and
  # brute-force permutations for terminal routing (no production DP helpers).
  @lru_cache(None)
  def brute(k,history):
   if not k:
    nodes=set(history)
    if not nodes:return Fraction(0)
    return -min(sum(ins['costs'][a,b] for a,b in zip((0,)+p,p+(0,))) for p in itertools.permutations(nodes))
   reject=brute(k-1,history)
   return sum(max(reject,ins['revenues'][i]+brute(k-1,history+(i,))) if len(history)<2 else reject for i in (1,2))/Fraction(2)
  for k in range(5):
   row=dp.solve(k);self.assertEqual(Fraction(row['exact_numerator'],row['exact_denominator']),brute(k,()))
 def test_persistent_cache_reuses_certificates(self):
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'packing.sqlite'
   cache=PackingCache(path);dp=SingleTruckDP(instance(1,2),packing_cache=cache)
   expected=dp.solve(3);cache.close()
   cache=PackingCache(path)
   def forbidden(*a,**kw): raise AssertionError('Repeated oracle call')
   dp=SingleTruckDP(instance(1,2),packing_cache=cache,oracle=forbidden)
   self.assertEqual(dp.solve(3)['exact_numerator'],expected['exact_numerator'])
   with self.assertRaises(ValueError):cache[('invalid',)]='UNKNOWN'
   cache.close()

 def test_unknown_is_not_rejection(self):
  dp=SingleTruckDP(instance(),oracle=lambda *a,**kw:('UNKNOWN',None))
  with self.assertRaises(UnresolvedPacking):dp.solve(1)
  self.assertEqual(len(dp.packing_cache),0)
 def test_support_tours_against_permutations(self):
  ins=instance(4,4);dp=SingleTruckDP(ins)
  for mask in range(1,16):
   nodes=[i+1 for i in range(4) if mask&(1<<i)]
   optimum=min(sum(ins['costs'][a,b] for a,b in zip((0,)+p,p+(0,))) for p in itertools.permutations(nodes))
   self.assertEqual(dp.routes[mask],optimum)
 def test_reject_unprofitable_request(self):
  ins=instance(1,1);ins['revenues'][1]=1
  dp=SingleTruckDP(ins);self.assertEqual(dp.solve(3)['expected_profit'],0)
  self.assertEqual(dp.decision(3,(0,),1),'reject')

if __name__=='__main__':unittest.main()
