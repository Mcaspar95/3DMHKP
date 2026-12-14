from pathlib import Path
import sys,json,hashlib
r=Path(__file__).resolve().parent;app=Path('/Users/admin/python/3dkp_cvrp');sys.path.insert(0,str(app))
import packing_cp_oracle,packing_placement_oracle,packing_mim_oracle,packing_decomposed
for module in (packing_cp_oracle,packing_placement_oracle,packing_mim_oracle):assert Path(module.__file__).parent==app
for name,x in json.loads((r/'results/installation.json').read_text())['files'].items():assert hashlib.sha256((app/name).read_bytes()).hexdigest()==x['after']
p=dict(container=(3,2,1),allow_rotations=True,items=[((2,1,1),1)]*3)
for oracle in (packing_placement_oracle.packing_oracle,packing_mim_oracle.packing_oracle):assert oracle(p,[0,1,2],2)['status']=='FEASIBLE'
x=json.loads((r/'targets.json').read_text())[1]
z=packing_placement_oracle.packing_oracle(x['payload'],x['selected'],30)
assert z['status']=='INFEASIBLE',z
small=dict(container=[4,4,1],allow_rotations=True,items=[dict(dimensions=[2,2,1],profit=4)]*3+[dict(dimensions=[3,1,1],profit=3)])
a=packing_decomposed.solve_exact(small,time_limit=5);assert (a['status'],a['lower_bound'],a['upper_bound'])==('OPTIMAL',12,12)
q=dict(passed=True,application=str(app),hard_selected_case=z,small_optimum=a['lower_bound'])
(r/'results/installed_verification.json').write_text(json.dumps(q,indent=2)+'\n');print('Installed modules verified; the previously UNKNOWN selection is INFEASIBLE.')
