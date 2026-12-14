"""Exercise the public production API, optionally with staged modules."""
from pathlib import Path
import sys,json,hashlib,unittest
from unittest.mock import patch
r=Path(__file__).resolve().parent;app=Path('/Users/admin/python/3dkp_cvrp')
staged='--staged' in sys.argv
sys.path.insert(0,str(app))
if staged:sys.path.insert(0,str(r/'deployment'))
import packing_decomposed as public
from packing_decomposed import exact as model
import packing_cp_oracle as wrapper
import packing_bar_oracle as bar
from packing_geometry import validate_packing
if staged:
 p=r/'deployment/packing_decomposed/exact.py'
 exec(compile(p.read_text(),str(p),'exec'),model.__dict__)
 public._solve_exact=model.solve_exact
expected=r/'deployment' if staged else app
assert Path(wrapper.__file__).resolve()==expected/'packing_cp_oracle.py'
assert Path(bar.__file__).resolve()==expected/'packing_bar_oracle.py'
source=dict(container=[4,4,1],allow_rotations=True,items=[dict(dimensions=[2,2,1],profit=4,copies=3),dict(dimensions=[3,1,1],profit=3)])
checks=[]
class DeploymentSmoke(unittest.TestCase):
 def test_bar_public_api_reaches_oracle_and_proves_optimum(self):
  unknown=dict(status='UNKNOWN',packing=None,core=[])
  with patch.object(model,'greedy_packing',return_value=[]),patch('packing_geometry.greedy_packing',return_value=[]),patch('packing_cp_oracle_legacy.packing_oracle',return_value=unknown),patch('packing_placement_oracle.packing_oracle',return_value=dict(unknown,reason='complete placement count exceeds guard')),patch.object(bar,'packing_oracle',wraps=bar.packing_oracle) as called:
   answer=public.solve_exact(source,time_limit=5,stage='volume',oracle_large_placement_strategy='bar')
   self.assertGreater(called.call_count,0)
  self.assertEqual((answer['status'],answer['lower_bound'],answer['upper_bound']),('OPTIMAL',12,12))
  self.assertEqual(answer['oracle_large_placement_strategy'],'bar')
  self.assertGreater(answer['stats']['infeasibility_cuts'],0)
  self.assertEqual(validate_packing(public.prepare(source),answer['packing']),12)
  checks.append(dict(check='public bar API forced fallback',status=answer['status'],lower=12,upper=12,oracle_calls=called.call_count,infeasibility_cuts=answer['stats']['infeasibility_cuts']))
 def test_default_and_option_validation(self):
  answer=public.solve_exact(source,time_limit=5)
  self.assertEqual((answer['status'],answer['lower_bound'],answer['upper_bound']),('OPTIMAL',12,12))
  self.assertEqual(answer['oracle_large_placement_strategy'],'mim')
  for args in (dict(oracle_large_placement_strategy='bad'),dict(oracle_large_placement_strategy='bar',oracle_backend='scip-auto')):
   with self.assertRaises(ValueError):public.solve_exact(source,**args)
  checks.append(dict(check='default oracle unchanged and invalid options rejected',status=answer['status']))
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DeploymentSmoke))
record=dict(passed=result.wasSuccessful(),tests=result.testsRun,mode='staged' if staged else 'installed',checks=checks,source_hashes={name:hashlib.sha256((expected/name).read_bytes()).hexdigest() for name in ('packing_cp_oracle.py','packing_bar_oracle.py','packing_decomposed/exact.py')})
(r/'results'/('deployment_staged.json' if staged else 'deployment_installed.json')).write_text(json.dumps(record,indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
