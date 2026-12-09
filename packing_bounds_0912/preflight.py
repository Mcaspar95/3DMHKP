from pathlib import Path
import sys,unittest,json,os
r=Path(__file__).resolve().parent
if (r/'runtime.json').exists():os.environ['PACKING_HIGHS_LIBRARY']=json.loads((r/'runtime.json').read_text())['highs_library']
sys.path.insert(0,str(r/'tests'))
import test_exact_changes,test_decomposed_regression,test_integrated_regression,test_stronger_oracle,test_bar_oracle
modules=[test_exact_changes,test_decomposed_regression,test_integrated_regression,test_stronger_oracle,test_bar_oracle]
suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
result=unittest.TextTestRunner(verbosity=2).run(suite)
(r/'preflight_result.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun),indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
