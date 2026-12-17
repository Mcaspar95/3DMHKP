"""Independent input/packing/state and live-controller audits for the C port."""
import json,sys
if __package__:
 from .anchor_input import orientations, read_records
else:
 from anchor_input import orientations, read_records
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'reference'))
from adaptive_anchor_temperature import PopulationPlateauCooling

def load_input(path):
 cap,records,planar=read_records(path)
 items={i:dict(dims=[x,y,z],profit=profit) for i,x,y,z,profit in records}
 return dict(n=len(items),cap=cap,items=items,planar=planar)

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
  choices=orientations(data['items'][ids[i]]['dims'],data.get('planar',False))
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
 assert r['status']=='complete' and r['budget_seconds']==seconds
 # Older results used unrestricted 3D orientation indices even for flat inputs.
 if 'dimensions' in r:
  assert r['dimensions']==(2 if data['planar'] else 3)
 else:
  data['planar']=False
 assert r['steps']==sum(r['move_counts']) and r['accepted']<=r['steps']
 assert r['accepted_changed']<=r['accepted'] and r['unchanged']<=r['steps']
 audit_packing(data,r['packing'],r['revenue'])
 for key in ('current_state','best_state'):
  s=r[key];n=data['n'];assert sorted(s['order'])==list(range(n));assert len(s['assignment'])==len(s['orientations'])==len(s['anchors'])==n
  assert all(a in (0,1) for a in s['assignment'])
  if not r['rotations']:assert not any(s['orientations'])
  if data['planar']:assert all(p[2]==0 for p in s['anchors'])
  for p in s['anchors']:assert all(0<=p[a]<=data['cap'][a] for a in range(3))
 decoded,profit=decode_state(data,r['best_state']);assert decoded==r['packing'] and profit==r['revenue']
 current,current_profit=decode_state(data,r['current_state']);assert current_profit==r['current_revenue'];audit_packing(data,current,current_profit)
 if r.get("annealing_policy") in ("fixed_plan","relaxation_total"):
  return audit_temperatures(folder,r,seconds)
 if r.get("annealing_policy")=="staged_reheating":
  return audit_stages(folder,data,r,seconds)
 history=[json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
 assert history[0]['seconds']==0 and all(0<=h['seconds']<=seconds for h in history)
 assert all(a['seconds']<=b['seconds'] and a['best']<=b['best'] for a,b in zip(history,history[1:]))
 assert max(h['best'] for h in history)==r['revenue']
 controller=PopulationPlateauCooling(100,3,.95);temperature=max(1.,.05*sum(x['profit'] for x in data['items'].values()))
 count=0;previous=0.;last=0.
 with (folder/'samples.jsonl').open() as stream:
  for line in stream:
   s=json.loads(line);count+=1
   assert s['sample']==count and previous<s['seconds']<seconds
   assert 0<=s['current']<=sum(x['profit'] for x in data['items'].values())
   temperature=controller(count,s['current'],temperature)
   assert temperature==s['temperature'];previous=last=s['seconds']
 windows=[json.loads(line) for line in (folder/'cooling.jsonl').read_text().splitlines()]
 assert count==r['cooling_samples'] and len(windows)==r['cooling_windows']==len(controller.windows)
 for actual,expected in zip(windows,controller.windows):
  for a,b in [('sample','sweep'),('mean','mean'),('previous_best_mean','previous_best_mean'),('cooled','cooled'),('before','temperature_before'),('after','temperature_after')]:assert actual[a]==expected[b],(a,actual,expected)
 assert temperature==r['final_temperature']
 assert r['temperature_changes']==sum(w['cooled'] for w in windows)
 return dict(status='passed',profit=r['revenue'],steps=r['steps'],seconds=r['elapsed_seconds'],cpu_seconds=r['cpu_seconds'],
     proposals_per_second=r['steps']/r['elapsed_seconds'],samples=count,mean_sample_interval=last/count if count else None,
     cooling_windows=len(windows),temperature_changes=r['temperature_changes'],history=history)


def audit_stages(folder,data,r,seconds):
 history=[json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
 assert history[0]['seconds']>=0 and all(0<=h['seconds']<=seconds for h in history)
 assert all(a['seconds']<=b['seconds'] and a['best']<=b['best'] for a,b in zip(history,history[1:]))
 assert max(h['best'] for h in history)==r['revenue']
 plan=r['stage_plan'];assert plan and plan[0]['start']==0
 assert all(p['interval']>0 and p['target']>0 for p in plan)
 assert all(a['start']<b['start'] for a,b in zip(plan,plan[1:]))
 reheats=[json.loads(line) for line in (folder/'reheats.jsonl').read_text().splitlines()]
 assert len(reheats)==r['stages_entered']-1==len(plan)-1
 assert [x['stage'] for x in reheats]==list(range(1,len(plan)))
 ends=[x for x in history if x['kind']=='stage_end'];starts=[x for x in history if x['kind']=='reheat']
 assert len(ends)==len(starts)==len(reheats)
 for e,h,j in zip(ends,starts,reheats):
  assert e['seconds']==h['seconds']==j['seconds']
  assert e['temperature']==j['before'] and h['temperature']==j['after']
  for key in ('current','best','steps'):assert e[key]==h[key]==j[key]
 controller=PopulationPlateauCooling(100,3,.95)
 temperature=plan[0]['target'];assert history[0]['temperature']==temperature
 count=0;previous=0.;stage=0;next_reheat=0;expected=[];last=0.
 samples=[json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
 events=sorted([(j['seconds'],0,j) for j in reheats]+[(v['seconds'],1,v) for v in samples],key=lambda x:(x[0],x[1]))
 for elapsed,kind,v in events:
  if kind==0:
   stage+=1;p=plan[stage]
   assert v['stage']==stage and v['sample']==count and v['scheduled_seconds']==p['start']
   assert p['start']<=elapsed<seconds and v['before']==temperature
   assert v['target']==p['target'] and v['interval']==p['interval']
   temperature=max(temperature,p['target']);assert v['after']==temperature
   controller=PopulationPlateauCooling(100,3,.95);previous=elapsed
  else:
   count+=1
   assert v['stage']==stage and v['sample']==count and previous<elapsed<seconds
   assert elapsed-previous>=plan[stage]['interval']-1e-7
   assert 0<=v['current']<=sum(x['profit'] for x in data['items'].values())
   n=len(controller.windows);temperature=controller(count,v['current'],temperature)
   assert v['temperature']==temperature
   if len(controller.windows)>n:expected.append(dict(controller.windows[-1],stage=stage,seconds=elapsed))
   previous=last=elapsed
 windows=[json.loads(line) for line in (folder/'cooling.jsonl').read_text().splitlines()]
 assert count==r['cooling_samples'] and len(windows)==r['cooling_windows']==len(expected)
 for actual,exp in zip(windows,expected):
  for a,b in [('stage','stage'),('seconds','seconds'),('sample','sweep'),('mean','mean'),('previous_best_mean','previous_best_mean'),('cooled','cooled'),('before','temperature_before'),('after','temperature_after')]:assert actual[a]==exp[b],(a,actual,exp)
 assert temperature==r['final_temperature']
 assert r['temperature_changes']==sum(w['cooled'] for w in windows)
 assert r['cooling_sample_interval_seconds']==plan[-1]['interval']
 assert abs(r['cooling_time_scale']*.01-plan[-1]['interval'])<1e-12
 if (folder/'trace.jsonl').exists():
  trace={x['step']:x for x in map(json.loads,(folder/'trace.jsonl').read_text().splitlines())}
  for j in reheats:
   for key in ('state_hash','rng_hash'):assert j[key]==trace[j['steps']][key]
   if j['steps']>0:assert j['best_state_hash']==trace[j['steps']]['best_state_hash']
 return dict(status='passed',profit=r['revenue'],steps=r['steps'],seconds=r['elapsed_seconds'],cpu_seconds=r['cpu_seconds'],
     proposals_per_second=r['steps']/r['elapsed_seconds'],samples=count,cooling_windows=len(windows),
     temperature_changes=r['temperature_changes'],reheats=len(reheats),history=history)


def audit_temperatures(folder, result, seconds):
    def events(filename):
        return [json.loads(row) for row in (folder / filename).read_text().splitlines()]

    history = events("history.jsonl")
    plan = result["stage_plan"]
    changes = events("temperatures.jsonl")
    assert result["cooling_samples"] == result["cooling_windows"] == result["temperature_changes"] == 0
    assert not events("samples.jsonl") and not events("cooling.jsonl")
    assert len(plan) == result["stages_entered"] == len(changes) + 1
    assert plan[0]["start"] == 0 and history[0]["kind"] == "initial"
    assert all(0 <= x["seconds"] <= seconds for x in history)
    assert all(a["seconds"] <= b["seconds"] and a["best"] <= b["best"]
               for a,b in zip(history,history[1:]))
    assert history[-1]["best"] == result["revenue"]
    stage = 0
    for i, event in enumerate(history):
        if event["kind"] == "set_temperature":
            previous = history[i-1]
            change = changes[stage]
            stage += 1
            assert previous["kind"] == "stage_end" and stage == change["stage"]
            for key in ("seconds","steps","best","current"):
                assert previous[key] == change[key] == event[key]
            assert plan[stage]["start"] == change["scheduled_seconds"]
            # Event times are serialized to nine decimal places.
            assert change["scheduled_seconds"] <= event["seconds"] + 1e-9
            assert change["before"] == plan[stage-1]["target"]
            assert change["after"] == change["target"] == plan[stage]["target"]
        assert event["temperature"] == plan[stage]["target"]
    assert stage == len(plan)-1 and result["final_temperature"] == plan[-1]["target"]
    return dict(status="passed",profit=result["revenue"],steps=result["steps"],
                seconds=result["elapsed_seconds"],cpu_seconds=result["cpu_seconds"],
                proposals_per_second=result["steps"]/result["elapsed_seconds"],
                transitions=stage,history=history)
