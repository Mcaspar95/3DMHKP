from pathlib import Path
import sys,json,time,hashlib
r=Path(__file__).resolve().parent;version=sys.argv[1];index=int(sys.argv[2]);limit=float(sys.argv[3]);out=Path(sys.argv[4])
sys.path.insert(0,str(r/'snapshots'/version))
from packing_cp_oracle import packing_oracle
from packing_geometry import validate_packing
from ortools.sat.python import cp_model as cp
x=json.loads((r/'targets.json').read_text())[index]
m=cp.CpModel();m.add(True);s=cp.CpSolver();s.parameters.num_search_workers=1;s.solve(m)
traces=[];original=cp.CpSolver.solve

def monitored(self,model,*args,**kw):
 t=time.perf_counter();status=original(self,model,*args,**kw)
 traces.append(dict(status=self.status_name(status),seconds=time.perf_counter()-t,branches=self.num_branches,conflicts=self.num_conflicts))
 return status
cp.CpSolver.solve=monitored
t=time.perf_counter();result=packing_oracle(x['payload'],x['selected'],limit,seed=0,hints=x['hints']);elapsed=time.perf_counter()-t
if result['status']=='FEASIBLE':
 validate_packing(x['payload'],result['packing']);assert {p['item'] for p in result['packing']}==set(x['selected'])
if result.get('incumbent'):validate_packing(x['payload'],result['incumbent'])
if result['status']=='UNKNOWN':assert result['core']==[]
y=dict(name=x['name'],rotate=x['rotate'],version=version,limit=limit,seconds=elapsed,selected=x['selected'],payload_hash=hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest(),result=result,traces=traces,branches=sum(c['branches'] for c in traces))
out.write_text(json.dumps(y,indent=2)+'\n');print(x['name'],x['rotate'],version,result['status'],round(elapsed,4),y['branches'],flush=True)
