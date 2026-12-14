from pathlib import Path
import sys,json,time,math
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'snapshots/after'))
from packing_cp_oracle import _strong_oracle
out=[]
for x in json.loads((r/'targets.json').read_text()):
 if x['previous_status']!='UNKNOWN':continue
 seen=set();p=x['payload'];ids=x['selected'];start=time.perf_counter()
 keys=[lambda i:math.prod(p['items'][i][0])]+[lambda i,k=k:sorted(p['items'][i][0])[k] for k in range(3)]
 for key in keys:
  ordered=sorted(ids,key=key,reverse=True)
  for n in (3,5,8,12):
   subset=tuple(sorted(ordered[:n]))
   if len(subset)>=len(ids) or subset in seen:continue
   seen.add(subset);t=time.perf_counter();z=_strong_oracle(p,subset,.3);a=dict(name=x['name'],rotate=x['rotate'],selected=subset,elapsed=time.perf_counter()-t,**z);out.append(a)
   print({k:v for k,v in a.items() if k not in ['packing']},flush=True)
   if z['status']=='INFEASIBLE':break
 print('TOTAL',x['name'],x['rotate'],time.perf_counter()-start,flush=True)
(r/'probes/subcores.json').write_text(json.dumps(out,indent=2)+'\n')
