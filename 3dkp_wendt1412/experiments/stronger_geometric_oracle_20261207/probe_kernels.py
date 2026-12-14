from pathlib import Path
import sys,json,time,itertools,math
from collections import defaultdict
r=Path(__file__).resolve().parent
while not (r/'results/fixed_selections.json').exists() or len(json.loads((r/'results/fixed_selections.json').read_text()))<12:time.sleep(1)
sys.path.insert(0,str(r/'snapshots/after'))
from packing_placement_oracle import packing_oracle
out=[]
for x in json.loads((r/'targets.json').read_text()):
 if x['previous_status']!='UNKNOWN':continue
 groups=defaultdict(list);p=x['payload']
 for i in x['selected']:
  a=p['items'][i][0];groups[tuple(sorted(a)) if p['allow_rotations'] else tuple(a)].append(i)
 if len(groups)>8:continue
 for a,b in itertools.combinations(groups,2):
  ids=groups[a]+groups[b]
  if len(ids)<6:continue
  t=time.perf_counter();z=packing_oracle(p,ids,3)
  q=dict(name=x['name'],rotate=x['rotate'],selected=ids,shapes=[a,b],elapsed=time.perf_counter()-t,**z);out.append(q);print({k:v for k,v in q.items() if k not in ['packing']},flush=True)
(r/'probes/kernels.json').write_text(json.dumps(out,indent=2)+'\n')
