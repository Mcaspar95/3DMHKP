"""Fleet-level approximate policy iteration, certified fixed assignments."""
import os
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,time,math
from pathlib import Path
from functools import lru_cache
import numpy as np
ROOT=Path('/Users/admin/python/3dkp_cvrp');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/integrated_five_truck_h100_pilot'))
import pilot as p
for row in json.loads((ROOT/'experiments/overlapping_partitions_h50_h100/additional_geometry.json').read_text()):
 if row['verdict']!='UNKNOWN':p.cert[tuple(row['counts'])]=row['verdict']=='FEASIBLE'
IDS=np.arange(1,51);WEIGHT=np.array([p.weight[i] for i in IDS]);UNITS=np.array([p.units[i] for i in IDS]);REVENUE=UNITS*100;GROUP=np.array([p.group[i] for i in IDS]);GV=np.array([math.prod(s)//216 for s in p.shapes]);MODEL=None

def clone(ts):return [{k:(v.copy() if isinstance(v,list) else v) for k,v in tr.items()} for tr in ts]
def add(ts,g,i):
 q=clone(ts);p.put(q[g],i);q[g]['route']=p.improve(q[g]['route']);return q

def describe(ts):
 freev=np.array([28-t['units'] for t in ts],float);freew=np.array([160-t['weight'] for t in ts],float);costs=[];fits=[];covers=[]
 for t in ts:
  route=np.array(t['route']);a,b=route[:-1],route[1:]
  ins=np.min(p.cost[a[:,None],IDS]+p.cost[IDS,b[:,None]]-p.cost[a,b][:,None],axis=0).astype(float)
  covered=np.zeros(50,float)
  for i in t['route']:
   if i:covered[i-1]=1;ins[i-1]=0
  shape=t['shape'];gf=[]
  for g in range(p.G):
   c=shape.copy();c[g]+=1;gf.append(t['units']+GV[g]<=28 and p.packable(tuple(c)))
  fit=np.array(gf)[GROUP]&(WEIGHT+t['weight']<=160)
  costs.append(ins);fits.append(fit);covers.append(covered)
 return freev,freew,np.array(costs),np.array(fits),np.array(covers)

def features(ts,k):
 freev,freew,ins,fit,cover=describe(ts);cost=sum(p.route_length(t['route']) for t in ts)
 fleetv=freev.sum()/140;fleetw=freew.sum()/800;kk=k/100;tau=k/(k+15) if k else 0
 minins=ins.min(axis=0)/100;fitcost=np.where(fit,ins,150).min(axis=0)/100
 fcount=fit.sum(axis=0)/5;coverage=cover.sum(axis=0)/5
 shape=np.array([t['shape'] for t in ts],float);shape_sum=shape.sum(axis=0)/140;shape_sq=(shape**2).sum(axis=0)/784
 # Nonlinear basis describing capacity, fragmentation, spatial coverage and shared opportunities.
 core=np.concatenate(([1,kk,math.sqrt(kk),fleetv,fleetw,cost/1000],np.sort(freev)/28,np.sort(freew)/160,shape_sum,shape_sq,minins,fitcost,fcount,coverage))
 pressure=min(3.,k*UNITS.mean()/max(1,freev.sum()))/3
 base=np.concatenate((core,core*tau,core*pressure))
 hinges=[]
 for demand in [k*UNITS.mean()/140,k*WEIGHT.mean()/800]:
  for cap in [fleetv,fleetw]:
   for offset in [-.4,-.2,0,.2,.4]:hinges.append(max(0,cap-demand-offset))
 # Block arrival demand versus remaining truck-level resources.
 for mult in [.25,.5,1,2,4]:
  hinges.extend([min(fleetv,kk*mult),min(fleetw,kk*mult)])
 return np.concatenate((base,np.array(hinges))),cost

def candidates(ts,i):
 return [(-1,ts)]+[(g,add(ts,g,i)) for g in range(5) if p.possible(ts[g],i)]

def pricing_action(ts,i,k,bid=None):
 if bid is None:bid=p.prices(ts,k)
 marginal=min(p.insertion(t,i)[0] for t in ts)
 if p.rev[i]-marginal/(1+k/50)-bid[0]*p.units[i]-bid[1]*p.weight[i]<-1e-7:return -1
 g=p.best_place(ts,i,'route');return -1 if g is None else g

def load_model(path):
 with np.load(path) as d:return {k:d[k] for k in d.files}

def adp_action(ts,i,k,model):
 choices=candidates(ts,i)
 if len(choices)==1:return -1
 if k==0:
  # Exact terminal costs at the actual last arrival.
  vals=[(p.rev[i] if g>=0 else 0)-sum(p.terminal_route(tuple(sorted(set(t['load']))))[0] for t in q) for g,q in choices]
 else:
  rows=[features(q,k) for g,q in choices];X=np.stack([v[0] for v in rows]);gain=((X-model['mean'])/model['scale'])@model['coef']+float(model['intercept'])
  # A continuation may always reject. Fleet volume also bounds future gross revenue.
  caps=np.array([min(100*sum(28-t['units'] for t in q),k*int(REVENUE.max())) for g,q in choices]);gain=np.clip(gain,0,caps)
  vals=gain-np.array([v[1] for v in rows])+np.array([p.rev[i] if g>=0 else 0 for g,q in choices])
 return choices[int(np.argmax(vals))][0]

def continuation(ts,future,model=None):
 ts=clone(ts);earned=0;bid=None
 for t,item in enumerate(future):
  i=int(item);k=len(future)-t-1
  if model is None:
   if t%5==0:bid=p.prices(ts,k)
   g=pricing_action(ts,i,k,bid)
  else:g=adp_action(ts,i,k,model)
  if g>=0:ts=add(ts,g,i);earned+=p.rev[i]
 return earned-sum(p.route_length(tr['route']) for tr in ts)

def task_data(task):
 index,roundno,modelpath=task;rng=np.random.default_rng(np.random.SeedSequence([381715,roundno,index]));model=load_model(modelpath) if modelpath else None
 H=int(rng.choice([50,100]));t=int(rng.integers(0,H));ts=[p.empty() for _ in range(5)];bid=None
 # Mixture covers the behavior policy and diverse feasible assignment histories.
 style=int(rng.integers(0,5))
 for z,item in enumerate(rng.integers(1,51,size=t)):
  i=int(item);k=H-z-1
  if style==0:
   gs=[g for g in range(5) if p.possible(ts[g],i)];g=int(rng.choice(gs)) if gs and rng.random()<.85 else -1
  elif model is not None and style<=3:g=adp_action(ts,i,k,model)
  else:
   if z%5==0:bid=p.prices(ts,k)
   g=pricing_action(ts,i,k,bid)
  if g>=0:ts=add(ts,g,i)
 i=int(rng.integers(1,51));k=H-t-1;choices=candidates(ts,i);futures=rng.integers(1,51,size=(4,k));X=[];Y=[]
 for g,q in choices:
  x,cost=features(q,k);X.append(x);Y.append(float(np.mean([continuation(q,f,model) for f in futures]))+cost)
 return dict(index=index,round=roundno,H=H,k=k,X=np.stack(X),Y=np.array(Y),unknown=[list(q) for q in sorted(p.uncertified)])

def run_policy(task):
 H,index,stream,modelpath=task;model=load_model(modelpath) if modelpath else None;ts=[p.empty() for _ in range(5)];decision=[];bid=None;start=time.time()
 for t,item in enumerate(stream):
  i=int(item);k=H-t-1
  if model is None:
   if t%5==0:bid=p.prices(ts,k)
   g=pricing_action(ts,i,k,bid)
  else:g=adp_action(ts,i,k,model)
  decision.append(g)
  if g>=0:ts=add(ts,g,i)
 revenue=sum(p.rev[int(i)] for i,g in zip(stream,decision) if g>=0);costs=[p.terminal_route(tuple(sorted(set(tr['load'])))) for tr in ts];assert all(e for v,e in costs);routing=sum(v for v,e in costs)
 for tr in ts:assert tr['weight']<=160 and p.packable(tuple(tr['shape']))
 return dict(H=H,stream=index,revenue=revenue,routing=routing,net=revenue-routing,decisions=decision,truck_loads=[tr['load'] for tr in ts],seconds=time.time()-start)
