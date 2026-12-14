"""Independent input/packing/state and live-controller audits for the C port."""
import json,sys
from itertools import permutations
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'reference'))
from adaptive_anchor_temperature import PopulationPlateauCooling

def load_input(path):
 words=list(map(int,Path(path).read_text().split()));n,*cap=words[:4]
 assert len(words)==4+5*n
 items={}
 for i in range(n):
  customer,x,y,z,profit=words[4+5*i:9+5*i];items[customer]=dict(dims=[x,y,z],profit=profit)
 assert len(items)==n
 return dict(n=n,cap=cap,items=items)

def audit_packing(data,boxes,profit):
 seen=set();total=0
 for i,b in enumerate(boxes):
  customer=b['customer'];p=b['position'];d=b['dims'];assert customer in data['items'] and customer not in seen;seen.add(customer)
  assert all(type(v) is int for v in p+d) and len(p)==len(d)==3
  assert sorted(d)==sorted(data['items'][customer]['dims'])
  assert all(0<=p[a] and p[a]+d[a]<=data['cap'][a] for a in range(3))
  for other in boxes[i+1:]:
   assert any(p[a]+d[a]<=other['position'][a] or other['position'][a]+other['dims'][a]<=p[a] for a in range(3))
  total+=data['items'][customer]['profit']
 assert total==profit

def decode_state(data,state):
 ids=list(data['items']);boxes=[];profit=0
 for i in state['order']:
  assert state['assignment'][i] in (0,1)
  choices=list(dict.fromkeys(permutations(data['items'][ids[i]]['dims'])))
  assert 0<=state['orientations'][i]<len(choices)
  if not state['assignment'][i]:continue
  d=choices[state['orientations'][i]];p=list(state['anchors'][i]);axis=0;feasible=True
  while axis<3 and feasible:
   lower=0;upper=2147483647
   for b in boxes:
    q=b['position'];e=b['dims']
    if all(q[a]<p[a]+d[a] and q[a]+e[a]>p[a] for a in range(3) if a!=axis):
     far=q[axis]+e[axis]
     if far<=p[axis]:lower=max(lower,far)
     else:upper=min(upper,q[axis])
   if upper-lower<d[axis]:feasible=False
   elif p[axis]>lower:p[axis]=lower;axis=0
   else:axis+=1
  if feasible and all(p[a]+d[a]<=data['cap'][a] for a in range(3)):
   boxes.append(dict(customer=ids[i],position=p,dims=list(d)));profit+=data['items'][ids[i]]['profit']
 return boxes,profit

def audit_run(folder,input_path,seconds):
 folder=Path(folder);data=load_input(input_path);r=json.loads((folder/'result.json').read_text())
 assert r['status']=='complete' and r['budget_seconds']==seconds and r['rotations']
 assert r['steps']==sum(r['move_counts']) and r['accepted']<=r['steps']
 assert r['accepted_changed']<=r['accepted'] and r['unchanged']<=r['steps']
 audit_packing(data,r['packing'],r['revenue'])
 for key in ('current_state','best_state'):
  s=r[key];n=data['n'];assert sorted(s['order'])==list(range(n));assert len(s['assignment'])==len(s['orientations'])==len(s['anchors'])==n
  assert all(a in (0,1) for a in s['assignment'])
  for p in s['anchors']:assert all(0<=p[a]<=data['cap'][a] for a in range(3))
 decoded,profit=decode_state(data,r['best_state']);assert decoded==r['packing'] and profit==r['revenue']
 current,current_profit=decode_state(data,r['current_state']);assert current_profit==r['current_revenue'];audit_packing(data,current,current_profit)
 history=[json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
 assert history[0]['seconds']>=0 and all(0<=h['seconds']<=seconds for h in history)
 assert all(a['seconds']<=b['seconds'] and a['best']<=b['best'] for a,b in zip(history,history[1:]))
 assert max(h['best'] for h in history)==r['revenue']
 controller=PopulationPlateauCooling(100,3,.95);temperature=max(1.,.05*sum(x['profit'] for x in data['items'].values()))
 count=0;previous=0.;last=0.
 with (folder/'samples.jsonl').open() as stream:
  for line in stream:
   s=json.loads(line);count+=1
   assert s['sample']==count and previous<s['seconds']<seconds
   interval=r.get('cooling_sample_interval_seconds',.01)
   assert s['seconds']-previous>=interval-1e-7, (s['seconds'],previous,interval)
   assert 0<=s['current']<=sum(x['profit'] for x in data['items'].values())
   temperature=controller(count,s['current'],temperature)
   assert temperature==s['temperature'];previous=last=s['seconds']
 windows=[json.loads(line) for line in (folder/'cooling.jsonl').read_text().splitlines()]
 assert abs(r.get('cooling_sample_interval_seconds',.01)-.01*r.get('cooling_time_scale',1))<1e-12
 assert count==r['cooling_samples'] and len(windows)==r['cooling_windows']==len(controller.windows)
 for actual,expected in zip(windows,controller.windows):
  for a,b in [('sample','sweep'),('mean','mean'),('previous_best_mean','previous_best_mean'),('cooled','cooled'),('before','temperature_before'),('after','temperature_after')]:assert actual[a]==expected[b],(a,actual,expected)
 assert temperature==r['final_temperature']
 assert r['temperature_changes']==sum(w['cooled'] for w in windows)
 return dict(status='passed',profit=r['revenue'],steps=r['steps'],seconds=r['elapsed_seconds'],cpu_seconds=r['cpu_seconds'],
     proposals_per_second=r['steps']/r['elapsed_seconds'],samples=count,mean_sample_interval=last/count if count else None,
     cooling_windows=len(windows),temperature_changes=r['temperature_changes'],history=history)
