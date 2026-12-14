from pathlib import Path
import sys,os,types,unittest,importlib.util,json,hashlib
R=Path(__file__).resolve().parent;app=Path('/Users/admin/python/3dkp_cvrp')
sys.path.insert(0,str(app));os.environ['PACKING_BOUNDS_BACKEND']='native'
import native_packing_bounds,packing_integrated,packing_decomposed
assert hasattr(native_packing_bounds.core,'cp_rows')
for m in [native_packing_bounds,packing_integrated,packing_decomposed]:assert str(Path(m.__file__).resolve()).startswith(str(app))
spec=importlib.util.spec_from_file_location('test_installed_integrated',app/'test_packing_integrated.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
b=types.ModuleType('test_installed_decomposed');b.__file__=str(R/'decomposed_v2/test_decomposed_regression.py')
exec(compile(Path(b.__file__).read_text().replace('decomposed_archive','packing_decomposed'),b.__file__,'exec'),b.__dict__)
suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in [a,b])
result=unittest.TextTestRunner(verbosity=2).run(suite)
example=dict(container=[3,3,3],items=[dict(dimensions=[2,2,2],profit=8,copies=2)],allow_rotations=True)
public=packing_decomposed.solve_exact(example,time_limit=3)
assert public['status']=='OPTIMAL' and public['lower_bound']==public['upper_bound']==8 and public['stage']=='enhanced'
record=dict(tests=result.testsRun,success=result.wasSuccessful(),public_default_stage_verified=True,cpp_row_preprocessor_loaded=True,modules={m.__name__:str(Path(m.__file__).resolve()) for m in [native_packing_bounds,packing_integrated,packing_decomposed]})
(R/'results/installed_validation.json').write_text(json.dumps(record,indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
