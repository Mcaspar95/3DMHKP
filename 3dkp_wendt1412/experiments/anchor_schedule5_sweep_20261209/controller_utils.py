"""Frozen features and reference schedule from the previous 300-second pilot."""
import json, math
from pathlib import Path
NFEATURES=18
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)
def sigmoid(x):
 return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
def features(o,previous_best=None,previous_gain=0):
 t=min(1,max(0,o['seconds']/o['budget']));total=o['total_profit'];steps=max(1,o['window_steps'])
 recent=0 if previous_best is None else (o['best']-previous_best)/10000
 f=[1,t,t*t,*[math.exp(-((t-c)/.22)**2) for c in (.15,.4,.65,.9)],
  o['current']/total,o['best']/total,10*(o['best']-o['current'])/total,
  math.log(max(.1,o['temperature']))/math.log(.05*total),o['window_accepted']/steps,o['window_changed']/steps,
  o['window_downhill_accepted']/max(1,o['window_downhill']),min(1,o['stagnation_seconds']/o['budget']),
  min(5,recent),min(5,previous_gain),1-t]
 assert len(f)==NFEATURES and all(math.isfinite(x) for x in f)
 return f,recent
def reference_mu(o):
 lo=math.log(.1);hi=math.log(.05*o['total_profit']);t=min(1,max(0,o['seconds']/o['budget']))
 reference=(1-t)*hi+t*math.log(5.)
 p=max(.02,min(.98,(reference-lo)/(hi-lo)))
 return math.log(p/(1-p))
def temperature(z,total):return math.exp(math.log(.1)+sigmoid(z)*(math.log(.05*total)-math.log(.1)))

