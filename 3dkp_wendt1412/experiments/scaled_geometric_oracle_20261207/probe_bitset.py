from pathlib import Path
import sys,json,time
r=Path(__file__).resolve().parent;sys.path.insert(0,'/Users/admin/python/3dkp_cvrp');import native_packing_bounds;sys.path.insert(0,str(r/'snapshots/after'))
from packing_bar_oracle import packing_oracle
out=[]
for x in json.loads((r/'targets.json').read_text()):
 if x['previous_status']!='UNKNOWN':continue
 t=time.perf_counter();z=packing_oracle(x['payload'],x['selected'],20,scale_maps=False);a=dict(name=x['name'],rotate=x['rotate'],elapsed=time.perf_counter()-t,**z);out.append(a);print({k:v for k,v in a.items() if k not in ('packing','core')},flush=True)
(r/'probes/bar_bitset.json').write_text(json.dumps(out,indent=2)+'\n')
