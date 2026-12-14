import sys,json,time,gc
from pathlib import Path
import numpy as np
ROOT=Path('/Users/admin/python/3dkp_cvrp');OUT=Path(__file__).resolve().parent;SOURCE=ROOT/'experiments/sdp_length28_scip_h100_20261112'
sys.path[:0]=[str(ROOT),str(SOURCE)]
from rolling_dp import RollingDP
from instance_io import load_instance
D=-np.inf;U=np.inf;streams=np.load(OUT/'request_streams.npy');S,H=streams.shape;gross=np.zeros(S,np.int64);routing=np.zeros(S,np.int64);accepted=np.zeros((S,H),bool);records={};start=time.time()
for a in 'abcde':
 ins=load_instance(ROOT/f'instances/TRP/E-n51-28-{a}.json');dp=RollingDP(ins,SOURCE/'certified_packing.sqlite');terminal=(-dp.lo).astype(np.int64);policies=np.zeros((H+1,dp.N,(dp.M+7)//8),np.uint8)
 for h in range(1,H+1):
  L=np.nextafter((50-dp.N)*dp.lo,D);HI=np.nextafter((50-dp.N)*dp.hi,U)
  for j,r in enumerate(dp.revenues):
   dest=dp.next[j];safe=np.maximum(dest,0);known=(dest>=0)&(dp.status[safe]==1)
   al=np.nextafter(r+dp.lo[safe],D);ah=np.nextafter(r+dp.hi[safe],U)
   take=known&((al+ah)/2>(dp.lo+dp.hi)/2+1e-8);policies[h,j]=np.packbits(take)
   # Any unresolved numeric action comparison has negligible possible loss.
   loss=np.where(take,dp.hi-al,np.where(known,ah-dp.lo,0));assert float(loss.max())<1e-6
   L=np.nextafter(L+np.where(known,np.maximum(dp.lo,al),dp.lo),D)
   HI=np.nextafter(HI+np.where(known,np.maximum(dp.hi,ah),dp.hi),U)
  dp.lo=np.nextafter(L/50,D);dp.hi=np.nextafter(HI/50,U)
 states=np.zeros(S,np.int32);lookup=np.full(51,-1,np.int32)
 for j,i in enumerate(sorted(ins['items'])):lookup[i]=j
 local_gross=np.zeros(S,np.int64);local_counts=np.zeros(S,np.int32)
 for t in range(H):
  js=lookup[streams[:,t]];rows=np.flatnonzero(js>=0);j=js[rows];ix=states[rows]
  take=((policies[H-t,j,ix//8]>>(7-ix%8))&1).astype(bool);yes=rows[take];dest=dp.next[js[yes],states[yes]]
  assert np.all(dest>=0) and np.all(dp.status[dest]==1)
  states[yes]=dest;local_gross[yes]+=dp.revenues[js[yes]].astype(np.int64);local_counts[yes]+=1;accepted[yes,t]=True
 gross+=local_gross;routing+=terminal[states]
 records[a]=dict(lower=float(dp.lo[0]),upper=float(dp.hi[0]),mean_revenue=float(local_gross.mean()),mean_routing=float(terminal[states].mean()))
 print('BASELINE',a,records[a],flush=True)
 del dp,policies,terminal,L,HI;gc.collect()
np.savez_compressed(OUT/'baseline_streams.npz',gross_revenue=gross,routing=routing,net=gross-routing,accepted=accepted)
(OUT/'baseline_results.json').write_text(json.dumps(dict(groups=records,expected_net_lower=sum(x['lower'] for x in records.values()),expected_net_upper=sum(x['upper'] for x in records.values()),seconds=time.time()-start),indent=2)+'\n');print('BASELINE_COMPLETE',time.time()-start,flush=True)
