from pathlib import Path
import sys,json,hashlib,itertools
r=Path(__file__).resolve().parent;app=Path('/Users/admin/python/3dkp_cvrp');sys.path.insert(0,str(app))
import packing_cp_oracle as oracle
import packing_decomposed as decomposition
import packing_decomposed.exact as exact
assert Path(oracle.__file__).parent==app and Path(exact.__file__).parent==app/'packing_decomposed'
for name,x in json.loads((r/'results/installation.json').read_text())['files'].items():assert hashlib.sha256((app/name).read_bytes()).hexdigest()==x['after']
cases=[dict(container=[3,3,3],allow_rotations=True,items=[dict(dimensions=[2,2,2],profit=p) for p in (1,3,7)]),dict(container=[4,4,1],allow_rotations=True,items=[dict(dimensions=[2,2,1],profit=4)]*3+[dict(dimensions=[3,1,1],profit=3)])]
for data,wanted in zip(cases,(7,12)):
 result=decomposition.solve_exact(data,time_limit=5)
 assert (result['status'],result['lower_bound'],result['upper_bound'])==('OPTIMAL',wanted,wanted),result
 assert exact.validate_packing(decomposition.prepare(data),result['packing'])==wanted
p=dict(container=(3,2,1),allow_rotations=True,items=[((2,1,1),1)]*3)
a=oracle._strong_oracle(p,[0,1,2],2);assert a['status']=='FEASIBLE';exact.validate_packing(p,a['packing'])
q=dict(container=(3,3,3),allow_rotations=True,items=[((2,2,2),1)]*2)
a=oracle._strong_oracle(q,[0,1],2);assert a['status']=='INFEASIBLE'
x=dict(passed=True,application=str(app),optimal_cases=2,direct_oracle_cases=2,loaded_modules=[oracle.__file__,exact.__file__])
(r/'results/installed_verification.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x,indent=2))
