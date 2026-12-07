import os,unittest
from unittest.mock import patch
from fractions import Fraction
import numpy as np
from scipy.sparse import csr_matrix
import knapsack_bounds as kb
class APITests(unittest.TestCase):
 def test_native_public_api_and_exact_row_reduction(self):
  with patch.dict(os.environ,PACKING_BOUNDS_BACKEND='native'):
   p,A,b,meta=kb.build((3,3,3),[((2,2,2),8),((2,2,2),7)],True)
   upper,_,cert=kb.certified_lp(p,A,b)
   self.assertEqual(upper,Fraction(8))
   X,y,stats=kb.compact_rows(csr_matrix([[2,2],[4,4]]),np.array([3,5]),np.array([0,1]))
   self.assertEqual(X.toarray().tolist(),[[1,1]]);self.assertEqual(y.tolist(),[1])
 def test_unknown_backend_rejected(self):
  with patch.dict(os.environ,PACKING_BOUNDS_BACKEND='invalid'):
   with self.assertRaises(ValueError):kb.build((2,2,2),[((1,1,1),1)])
if __name__=='__main__':unittest.main()
