import json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from fleet import OUT,ROOT,run_policy

def pooled(task):
 sys.path.insert(0,str(ROOT/'experiments/scenario_rollout_h50_h100'));import rollout
 H,s,stream,_=task;return rollout.run_stream((H,s,stream,'pricing'))

def main():
 choice=json.loads((OUT/'selection.json').read_text());model=str(OUT/(choice['selected_model']+'.npz'));streams=np.load(OUT/'validation/request_streams.npy');tasks=[]
 for method in ['matched_pricing','pooled_pricing','fleet_adp']:
  for H in [50,100]:
   for s,stream in enumerate(streams[:,:H]):tasks.append((method,(H,s,stream.tolist(),model if method=='fleet_adp' else None)))
 start=time.time();res={m:{str(H):[] for H in [50,100]} for m in ['matched_pricing','pooled_pricing','fleet_adp']}
 with ProcessPoolExecutor(max_workers=4) as pool:
  futures={pool.submit(pooled if m=='pooled_pricing' else run_policy,t):(m,t) for m,t in tasks}
  for count,f in enumerate(as_completed(futures),1):
   m,t=futures[f];r=f.result();res[m][str(t[0])].append(r)
   if count%200==0:print('EVAL',count,'of',len(tasks),'seconds',round(time.time()-start,1),flush=True)
 for m,byh in res.items():
  for H,rows in byh.items():
   rows.sort(key=lambda r:r['stream']);(OUT/'validation'/f'{m}_h{H}.json').write_text(json.dumps(rows))
 (OUT/'validation/timing.json').write_text(json.dumps(dict(wall_seconds=time.time()-start,selected_model=model),indent=2));print('COMPLETE',time.time()-start,flush=True)
if __name__=='__main__':main()
