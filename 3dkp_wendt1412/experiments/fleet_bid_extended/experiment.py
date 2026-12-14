import os
os.environ['VECLIB_MAXIMUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,time,math,subprocess,concurrent.futures,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path('/Users/admin/python/3dkp_cvrp');OLD=ROOT/'experiments/fleet_bid_agents';OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('bid_base',OLD/'core.py');B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
p=B.p;env=B.env;DIM=B.DIM;MODEL=None

def refresh():
 if (OUT/'geometry.json').exists():
  for r in json.loads((OUT/'geometry.json').read_text()):
   if r['verdict']!='UNKNOWN':p.cert[tuple(r['counts'])]=r['verdict']=='FEASIBLE'
 def checked(q):
  if q not in p.cert:p.uncertified.add(q);return False
  return p.cert[q]
 p.packable=checked
refresh()
def init(path):
 global MODEL
 MODEL=B.load(path);refresh()

def task(job):
 rnd,index=job;rng=np.random.default_rng(np.random.SeedSequence([2026111501,rnd,index]));H=(50,100)[index%2];t=int(rng.integers(H));ts=[p.empty() for _ in range(5)];p.uncertified.clear();u=rng.random();style='fleet' if u<.7 else ('pricing' if u<.9 else 'FCFS')
 for z,item in enumerate(rng.integers(1,51,size=t)):
  i=int(item);g=B.action(ts,i,H-z-1,style,MODEL)
  if g>=0:ts=env.add(ts,g,i)
 i=int(rng.integers(1,51));k=H-t-1;gs=[g for g,tr in enumerate(ts) if p.possible(tr,i)];X=[];Y=[];se=[]
 if gs:
  futures=rng.integers(1,51,size=(16,k));base=np.array([B.simulate(ts,f,'fleet',MODEL)[0].sum() for f in futures])
  for g in gs:
   q=env.add(ts,g,i);vals=np.array([B.simulate(q,f,'fleet',MODEL)[0].sum() for f in futures]);delta=base-vals;X.append(B.feature(ts,g,i,k,True));Y.append(delta.mean());se.append(delta.std(ddof=1)/4)
 return dict(index=index,H=H,k=k,X=np.array(X,np.float32).reshape(-1,DIM),Y=np.array(Y),SE=np.array(se),unknown=np.array(sorted(p.uncertified),np.int16).reshape(-1,p.G))

def geometry_job(job):
 shape,limit=job;folder=OUT/'geometry';folder.mkdir(exist_ok=True);key='_'.join(map(str,shape));items={};idx=1
 for dims,count in zip(p.shapes,shape):
  for _ in range(count):items[str(idx)]=dims;idx+=1
 ins=folder/f'{key}.json';ins.write_text(json.dumps(dict(items=items,container=[28,18,12],m=1,allow_rotations=True)));result=folder/f'{key}_{limit}s.json'
 if result.exists():
  prior=json.loads(result.read_text())
  return dict(counts=list(shape),verdict=prior['verdict'],seconds=prior['solve_seconds'],proof=str(result))
 with result.with_suffix('.log').open('w') as f:subprocess.run([str(ROOT/'.venv-scip/bin/python'),str(ROOT/'experiments/scip_hour_20261109/scip_packing.py'),str(ins),'--formulation','placements','--seconds',str(limit),'--output',str(result)],stdout=f,stderr=subprocess.STDOUT,check=True)
 d=json.loads(result.read_text());return dict(counts=list(shape),verdict=d['verdict'],seconds=d['solve_seconds'],proof=str(result))

def resolve(shapes):
 refresh();todo=sorted({tuple(map(int,q)) for q in shapes}-set(p.cert));existing=json.loads((OUT/'geometry.json').read_text()) if (OUT/'geometry.json').exists() else [];by={tuple(r['counts']):r for r in existing}
 for limit in (10,60,300):
  if not todo:break
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   for r in pool.map(geometry_job,[(q,limit) for q in todo]):by[tuple(r['counts'])]=r;print('GEOMETRY',r['counts'],r['verdict'],r['seconds'],flush=True)
  (OUT/'geometry.json').write_text(json.dumps(list(by.values()),indent=2));refresh();todo=[q for q in todo if q not in p.cert]
 if todo:raise RuntimeError(f'Unresolved geometry after 300s: {todo}')

def dataset(rnd,path):
 folder=OUT/f'round{rnd}';folder.mkdir(exist_ok=True);pending=[i for i in range(3000) if not (folder/f'task_{i:04d}.npz').exists()];start=time.time()
 while True:
  if pending:
   with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(str(path),)) as pool:
    for done,r in enumerate(pool.map(task,[(rnd,i) for i in pending],chunksize=5),1):
     np.savez_compressed(folder/f"task_{r['index']:04d}.npz",**r)
     if done%100==0:print('DATA',rnd,done,'of',len(pending),'seconds',round(time.time()-start,1),flush=True)
  rows=[];unknown=set();affected=[]
  for i in range(3000):
   with np.load(folder/f'task_{i:04d}.npz') as z:r={k:z[k] for k in z.files}
   rows.append(r)
   if len(r['unknown']):unknown.update(tuple(q) for q in r['unknown']);affected.append(i)
  if not unknown:break
  resolve(unknown);pending=affected;print('REPLAY',rnd,len(pending),'contexts',flush=True)
 X=np.concatenate([r['X'] for r in rows]);Y=np.concatenate([r['Y'] for r in rows]);SE=np.concatenate([r['SE'] for r in rows]);np.savez_compressed(folder/'dataset.npz',X=X,Y=Y,SE=SE);(folder/'data_summary.json').write_text(json.dumps(dict(contexts=3000,rows=len(Y),rollouts=16,mean_paired_se=float(SE.mean()),seconds=time.time()-start,continuation=str(path)),indent=2));return X,Y

def train(rnd,X,Y,path):
 folder=OUT/f'round{rnd}';old=B.load(path);mean=X.mean(0);std=np.maximum(X.std(0),.1);offset=float(Y.mean());w=[old[f'w{i}'].copy() for i in range(6)];w[1]+=((mean-old['mean'])/old['std'])@w[0];w[0]*=(std/old['std'])[:,None];w[5]+=(float(old['offset'])-offset)/100
 # Verify that normalization changes preserve the starting function.
 probe=X[:100];before=B.predict(probe,old);after=B.forward(((probe-mean)/std).astype(np.float32),w)[0]*100+offset;assert np.max(np.abs(before-after))<.01
 x=((X-mean)/std).astype(np.float32);y=((Y-offset)/100).astype(np.float32);rng=np.random.default_rng(451+rnd);mom=[np.zeros_like(q) for q in w];vel=[q.copy() for q in mom];ix=np.arange(len(y));step=0;hist=[];start=time.time()
 for epoch in range(1,4001):
  rng.shuffle(ix);lr=.0003 if epoch<=1000 else (.0001 if epoch<=2500 else .00003)
  for z in range(0,len(ix),512):
   b=ix[z:z+512];out,(xx,a,c)=B.forward(x[b],w);dy=(2/len(b)*(out-y[b]))[:,None];dc=dy@w[4].T*(1-c*c);da=dc@w[2].T*(1-a*a);gr=[xx.T@da,da.sum(0),a.T@dc,dc.sum(0),c.T@dy,dy.sum(0)];step+=1
   for j in range(6):
    g=gr[j]+(1e-5*w[j] if j%2==0 else 0);mom[j]=.9*mom[j]+.1*g;vel[j]=.999*vel[j]+.001*g*g;w[j]-=lr*(mom[j]/(1-.9**step))/(np.sqrt(vel[j]/(1-.999**step))+1e-8)
  if epoch in (100,500,1000,2000,4000):
   rmse=float(np.sqrt(np.mean((B.forward(x,w)[0]*100+offset-Y)**2)));hist.append(dict(epoch=epoch,rmse=rmse,seconds=time.time()-start));np.savez(folder/f'model_{epoch}.npz',**{f'w{i}':q for i,q in enumerate(w)},mean=mean,std=std,offset=offset,epoch=epoch);(folder/'training.json').write_text(json.dumps(hist,indent=2));print('TRAIN',rnd,epoch,rmse,flush=True)

def eval_job(job):
 mode,path,H,s,stream=job;refresh();p.uncertified.clear();m=B.load(path) if path else None;values,ts,dec,_=B.simulate([p.empty() for _ in range(5)],stream[:H],mode,m,True);gross=sum(p.rev[int(i)] for i,g in zip(stream[:H],dec) if g>=0)
 for tr in ts:assert tr['weight']<=160 and p.cert.get(tuple(tr['shape'])) is True
 return dict(stream=s,H=H,net=float(values.sum()),revenue=float(gross),routing=float(gross-values.sum()),decisions=dec,loads=[t['load'] for t in ts],unknown=[list(q) for q in p.uncertified])

def evaluate(methods,split,folder):
 n=200 if split=='validation' else 500;seed=2026111502 if split=='validation' else 2026111503;streams=np.random.default_rng(seed).integers(1,51,size=(n,100));np.save(OUT/f'{split}_streams.npy',streams);result={}
 # Replay only evaluated episodes affected by newly certified patterns.
 for name,(mode,path) in methods.items():
  result[name]={}
  for H in (50,100):
   pending=list(range(n));rows=[None]*n
   while pending:
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
     for r in pool.map(eval_job,[(mode,str(path) if path else None,H,s,streams[s]) for s in pending],chunksize=5):rows[r['stream']]=r
    unknown={tuple(q) for r in rows for q in r['unknown']}
    if not unknown:break
    resolve(unknown);pending=[r['stream'] for r in rows if r['unknown']]
   result[name][str(H)]=rows;(folder/f'{split}_{name}_{H}.json').write_text(json.dumps(rows));print('EVAL',split,name,H,np.mean([r['net'] for r in rows]),flush=True)
 return result

def main():
 original=OLD/'fleet_100.npz';incumbent=original;selections={}
 for rnd in (1,2,3):
  folder=OUT/f'round{rnd}';selection=folder/'selection.json'
  if selection.exists():r=json.loads(selection.read_text());incumbent=Path(r['path']);selections[str(rnd)]=r;continue
  X,Y=dataset(rnd,incumbent);train(rnd,X,Y,incumbent);candidates={'incumbent':('fleet',incumbent),**{str(e):('fleet',folder/f'model_{e}.npz') for e in (100,500,1000,2000,4000)}};val=evaluate(candidates,'validation',folder);scores={name:float(np.mean([r['net'] for H in ('50','100') for r in hs[H]])) for name,hs in val.items()};best=max(scores,key=scores.get);incumbent=candidates[best][1];record=dict(selected=best,path=str(incumbent),scores=scores);selection.write_text(json.dumps(record,indent=2));selections[str(rnd)]=record;print('SELECT',rnd,record,flush=True)
 (OUT/'selections.json').write_text(json.dumps(selections,indent=2));(OUT/'TRAINING_FROZEN').write_text('complete')
 methods={'original':('fleet',original),'pricing':('pricing',None),'FCFS':('FCFS',None),'fixed_ann':('fixed_ann',OLD/'pretrained_2000.npz')}
 for rnd,r in selections.items():methods[f'round{rnd}']=('fleet',Path(r['path']))
 evaluate(methods,'test',OUT);(OUT/'COMPLETE').write_text('complete')
if __name__=='__main__':main()
