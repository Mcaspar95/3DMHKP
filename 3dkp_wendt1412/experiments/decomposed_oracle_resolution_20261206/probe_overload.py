from pathlib import Path
import sys,json,time
r=Path(__file__).resolve().parent
while not (r/'results/fixed_selections.json').exists() or len(json.loads((r/'results/fixed_selections.json').read_text()))<12:time.sleep(1)
sys.path.insert(0,str(r/'snapshots/after'))
from packing_cp_oracle import _strong_oracle
from ortools.sat.python import cp_model as cp
original=cp.CpSolver.solve
params=dict(use_overload_checker_in_cumulative=True,use_timetable_edge_finding_in_cumulative=True,max_num_intervals_for_timetable_edge_finding=300,use_dynamic_precedence_in_cumulative=True,use_hard_precedences_in_cumulative=True)
def solve(self,model,*args,**kw):
 for k,v in params.items():setattr(self.parameters,k,v)
 return original(self,model,*args,**kw)
cp.CpSolver.solve=solve
out=[]
for x in json.loads((r/'targets.json').read_text()):
 if x['previous_status']!='UNKNOWN':continue
 t=time.perf_counter();z=_strong_oracle(x['payload'],x['selected'],15,hints=x['hints']);a=dict(name=x['name'],rotate=x['rotate'],elapsed=time.perf_counter()-t,parameters=params,**z);out.append(a);print({k:v for k,v in a.items() if k not in ['packing','core']},flush=True)
(r/'probes/overload.json').write_text(json.dumps(out,indent=2)+'\n')
