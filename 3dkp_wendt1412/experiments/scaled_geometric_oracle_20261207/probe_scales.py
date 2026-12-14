from pathlib import Path
import sys,json,time,copy
r=Path(__file__).resolve().parent
while not (r/'probes/bar_bitset.json').exists():time.sleep(1)
sys.path.insert(0,'/Users/admin/python/3dkp_cvrp');import native_packing_bounds;sys.path.insert(0,str(r/'snapshots/after'))
from packing_bar_oracle import packing_oracle
out=[]
for x in json.loads((r/'targets.json').read_text()):
 if x['previous_status']!='UNKNOWN':continue
 for grid in ([1] if not (x['name']=='ep3-40-U-R-90' and x['rotate']) else [3,4]):
  p=copy.deepcopy(x['payload'])
  p['container']=[c//grid for c in p['container']]
  for i in x['selected']:p['items'][i][0]=[d//grid for d in p['items'][i][0]]
  t=time.perf_counter();z=packing_oracle(p,x['selected'],20,scale_maps=True);a=dict(name=x['name'],rotate=x['rotate'],grid=grid,elapsed=time.perf_counter()-t,**z);out.append(a);print({k:v for k,v in a.items() if k not in ('packing','core')},flush=True)
(r/'probes/bar_scales.json').write_text(json.dumps(out,indent=2)+'\n')
