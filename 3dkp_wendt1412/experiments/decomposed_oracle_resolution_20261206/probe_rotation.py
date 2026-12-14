from pathlib import Path
import sys,json,time
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'snapshots/after'))
from packing_cp_oracle import _strong_oracle
out=[]
for x in json.loads((r/'targets.json').read_text()):
 if x['previous_status']!='UNKNOWN':continue
 t=time.perf_counter();z=_strong_oracle(x['payload'],x['selected'],15,hints=x['hints']);a=dict(name=x['name'],rotate=x['rotate'],elapsed=time.perf_counter()-t,**z);out.append(a);print({k:v for k,v in a.items() if k not in ['packing','core']},flush=True)
(r/'probes/rotation_order.json').write_text(json.dumps(out,indent=2)+'\n')
