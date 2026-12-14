import os
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from fleet import OUT,task_data,run_policy

def generate(n=2000):
 folder=OUT/'training';folder.mkdir(exist_ok=True);start=time.time();tasks=[(j,1,str(OUT.parent/'model_ridge100.npz')) for j in range(n) if not (folder/f'{j:05d}.npz').exists()];unknown=set()
 with ProcessPoolExecutor(max_workers=4) as pool:
  for count,f in enumerate(as_completed([pool.submit(task_data,t) for t in tasks]),1):
   r=f.result();np.savez_compressed(folder/f"{r['index']:05d}.npz",X=r['X'],Y=r['Y'],k=r['k'],H=r['H']);unknown.update(tuple(q) for q in r['unknown'])
   if count%50==0 or count==len(tasks):print('DATA',count,'of',len(tasks),'seconds',round(time.time()-start,1),flush=True)
 (OUT/'training_unknown_shapes.json').write_text(json.dumps(sorted(unknown)));print('DATA_COMPLETE',time.time()-start,flush=True)

def fit():
 allfiles=sorted((OUT/'training').glob('*.npz'));cut=max(1,int(.8*len(allfiles)));files=allfiles[:cut];heldout=allfiles[cut:];Xs=[];Ys=[];groups=[]
 for j,path in enumerate(files):
  with np.load(path) as d:Xs.append(d['X']);Ys.append(d['Y']);groups.extend([j]*len(d['Y']))
 X=np.concatenate(Xs);Y=np.concatenate(Ys);mean=X.mean(axis=0);scale=X.std(axis=0);scale[scale<1e-8]=1;Z=(X-mean)/scale;yc=Y-Y.mean();offset=0;D=Z.copy();dy=Y.copy()
 for xs,ys in zip(Xs,Ys):
  n=len(ys);D[offset:offset+n]-=D[offset:offset+n].mean(axis=0);dy[offset:offset+n]-=ys.mean();offset+=n
 gram=Z.T@Z+100*(D.T@D);rhs=Z.T@yc+100*(D.T@dy)
 rows=[]
 for ridge in [1.,10.,100.]:
  coef=np.linalg.solve(gram+ridge*np.eye(Z.shape[1]),rhs);path=OUT/f'model_ridge{int(ridge)}.npz';np.savez(path,coef=coef,mean=mean,scale=scale,intercept=Y.mean());pred=Z@coef+Y.mean();pair=D@coef
  errs=[];perrs=[]
  for test in heldout:
   with np.load(test) as d:
    pr=((d['X']-mean)/scale)@coef+Y.mean();err=pr-d['Y'];errs.extend(err);perrs.extend(err-err.mean())
  rows.append(dict(heldout_level_rmse=float(np.sqrt(np.mean(np.square(errs)))),heldout_centered_rmse=float(np.sqrt(np.mean(np.square(perrs)))),model=path.name,ridge=ridge,features=Z.shape[1],training_bundles=len(files),training_rows=len(Y),level_rmse=float(np.sqrt(np.mean((pred-Y)**2))),paired_centered_rmse=float(np.sqrt(np.mean((pair-dy)**2)))))
 (OUT/'fit.json').write_text(json.dumps(rows,indent=2));print('FIT',rows,flush=True)

def evaluate_dev(n=100):
 data=np.random.default_rng(381716).integers(1,51,size=(n,100));np.save(OUT/'development_streams.npy',data);tasks=[]
 for model in [None]+[str(OUT/f'model_ridge{r}.npz') for r in [1,10,100]]:
  for H in [50,100]:
   for s,stream in enumerate(data[:,:H]):tasks.append((H,s,stream.tolist(),model))
 results={};start=time.time()
 with ProcessPoolExecutor(max_workers=4) as pool:
  fs={pool.submit(run_policy,t):t for t in tasks}
  for count,f in enumerate(as_completed(fs),1):
   t=fs[f];key=Path(t[3]).stem if t[3] else 'matched_pricing';results.setdefault(key,[]).append(f.result())
   if count%100==0:print('DEV',count,'of',len(tasks),'seconds',round(time.time()-start,1),flush=True)
 (OUT/'development_results.json').write_text(json.dumps(results));summary={m:{str(H):float(np.mean([r['net'] for r in rows if r['H']==H])) for H in [50,100]} for m,rows in results.items()}
 candidates=[m for m in summary if m!='matched_pricing'];best=max(candidates,key=lambda m:sum(summary[m].values()))
 (OUT/'selection.json').write_text(json.dumps(dict(selected_model=best,criterion='Equal weight on mean net profit at horizons 50 and 100 on independent development streams',means=summary),indent=2));print('SELECT',best,summary,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='generate':generate(int(sys.argv[2]) if len(sys.argv)>2 else 2000)
 elif sys.argv[1]=='fit':fit()
 elif sys.argv[1]=='dev':evaluate_dev(int(sys.argv[2]) if len(sys.argv)>2 else 100)
