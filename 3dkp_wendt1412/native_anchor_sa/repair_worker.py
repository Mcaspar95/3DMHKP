"""Reference-free exchange-and-repack worker. Parent enforces the full wall deadline.
Receives only instance, incumbent packing, seed and candidate cursor; no BKS data.
"""
import copy,itertools,json,math,os,random,sys,time
from pathlib import Path
from ortools.sat.python import cp_model
if __package__:
 from .anchor_input import orientations, read_records
else:
 from anchor_input import orientations, read_records

def solve_fixed(data,packing,target,limit,deadline,random_seed):
 m=cp_model.CpModel();cap=data['containers']['1'];old={p['customer']:p for p in packing};pos={};dim={};moved={}
 for i in target:
  options=orientations(data['items'][str(i)],data.get('planar',False))
  pos[i]=[m.new_int_var(0,cap[a],f'p{i}_{a}') for a in range(3)]
  dim[i]=[m.new_int_var(min(o[a] for o in options),max(o[a] for o in options),f'd{i}_{a}') for a in range(3)]
  m.add_allowed_assignments(dim[i],options)
  for a in range(3):m.add(pos[i][a]+dim[i][a]<=cap[a])
  if i in old:
   moved[i]=m.new_bool_var(f'move{i}')
   for a in range(3):
    m.add(pos[i][a]==old[i]['position'][a]).only_enforce_if(moved[i].Not());m.add(dim[i][a]==old[i]['dims'][a]).only_enforce_if(moved[i].Not())
    m.add_hint(pos[i][a],old[i]['position'][a]);m.add_hint(dim[i][a],old[i]['dims'][a])
   m.add_hint(moved[i],0)
 for i,j in itertools.combinations(target,2):
  seps=[]
  for a in range(3):
   left=m.new_bool_var(f's{i}_{j}_{a}');right=m.new_bool_var(f's{j}_{i}_{a}')
   m.add(pos[i][a]+dim[i][a]<=pos[j][a]).only_enforce_if(left)
   m.add(pos[j][a]+dim[j][a]<=pos[i][a]).only_enforce_if(right);seps.extend((left,right))
  m.add_bool_or(seps)
 m.add(sum(moved.values())<=limit)
 solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=max(.001,deadline-time.monotonic());solver.parameters.num_search_workers=1;solver.parameters.random_seed=random_seed
 start=time.monotonic();status=solver.solve(m);row=dict(status=solver.status_name(status),seconds=time.monotonic()-start,allowed_moved_common=limit)
 if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
  boxes=[dict(customer=i,position=[solver.value(v) for v in pos[i]],dims=[solver.value(v) for v in dim[i]]) for i in target]
  changed=[i for i in target if i in old and (boxes[target.index(i)]['position']!=old[i]['position'] or boxes[target.index(i)]['dims']!=old[i]['dims'])]
  row.update(packing=boxes,changed=changed,profit=sum(data['revenues'][str(i)] for i in target))
 return row

def solve_optional(data,packing,free_limit,deadline,random_seed):
 m=cp_model.CpModel();old={p['customer']:p for p in packing};cap=data['containers']['1'];selected={};pos={};dim={};fixed={};ids=sorted(map(int,data['items']))
 for i in ids:
  selected[i]=m.new_bool_var(f'sel{i}');options=orientations(data['items'][str(i)],data.get('planar',False))
  pos[i]=[m.new_int_var(0,cap[a],f'p{i}_{a}') for a in range(3)];dim[i]=[m.new_int_var(min(o[a] for o in options),max(o[a] for o in options),f'd{i}_{a}') for a in range(3)]
  m.add_allowed_assignments(dim[i],options)
  for a in range(3):m.add(pos[i][a]+dim[i][a]<=cap[a]).only_enforce_if(selected[i])
  m.add_hint(selected[i],int(i in old))
  if i in old:
   fixed[i]=m.new_bool_var(f'fixed{i}');m.add(selected[i]==1).only_enforce_if(fixed[i]);m.add_hint(fixed[i],1)
   for a in range(3):
    m.add(pos[i][a]==old[i]['position'][a]).only_enforce_if(fixed[i]);m.add(dim[i][a]==old[i]['dims'][a]).only_enforce_if(fixed[i]);m.add_hint(pos[i][a],old[i]['position'][a]);m.add_hint(dim[i][a],old[i]['dims'][a])
 for i,j in itertools.combinations(ids,2):
  seps=[]
  for a in range(3):
   left=m.new_bool_var(f's{i}_{j}_{a}');right=m.new_bool_var(f's{j}_{i}_{a}');m.add(pos[i][a]+dim[i][a]<=pos[j][a]).only_enforce_if(left);m.add(pos[j][a]+dim[j][a]<=pos[i][a]).only_enforce_if(right);seps.extend((left,right))
  m.add_bool_or(seps+[selected[i].Not(),selected[j].Not()])
 m.add(sum(fixed.values())>=len(old)-free_limit)
 profit=sum(int(data['revenues'][str(i)])*selected[i] for i in ids);m.maximize(profit)
 s=cp_model.CpSolver();s.parameters.max_time_in_seconds=max(.001,deadline-time.monotonic());s.parameters.num_search_workers=1;s.parameters.random_seed=random_seed
 start=time.monotonic();status=s.solve(m);row=dict(status=s.status_name(status),seconds=time.monotonic()-start,free_limit=free_limit)
 if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
  boxes=[dict(customer=i,position=[s.value(x) for x in pos[i]],dims=[s.value(x) for x in dim[i]]) for i in ids if s.value(selected[i])]
  row.update(profit=sum(data['revenues'][str(p['customer'])] for p in boxes),packing=boxes,upper_bound=s.best_objective_bound)
 return row

def candidates(data,packing):
 present={p['customer'] for p in packing};missing=set(map(int,data['items']))-present;volume=sum(math.prod(p['dims']) for p in packing);rows=[];seen=set()
 for out in sorted(present):
  for k in (1,2):
   for inc in itertools.combinations(sorted(missing),k):
    gain=sum(data['revenues'][str(i)] for i in inc)-data['revenues'][str(out)];dv=sum(math.prod(data['items'][str(i)]) for i in inc)-math.prod(data['items'][str(out)])
    if gain<=0 or volume+dv>math.prod(data['containers']['1']):continue
    key=((tuple(sorted(data['items'][str(out)])),data['revenues'][str(out)]),tuple(sorted((tuple(sorted(data['items'][str(i)])),data['revenues'][str(i)]) for i in inc)))
    if key in seen:continue
    seen.add(key);rows.append(dict(rank=gain/max(1,dv),outgoing=[out],incoming=list(inc),gain=gain,volume_delta=dv,target=sorted(present-{out}|set(inc))))
 return sorted(rows,key=lambda x:-x['rank'])

def compact(packing,axes=(0,1,2)):
 boxes=copy.deepcopy(packing)
 while True:
  changed=False
  for b in boxes:
   for a in axes:
    lower=max([0]+[q['position'][a]+q['dims'][a] for q in boxes if q is not b and q['position'][a]+q['dims'][a]<=b['position'][a] and all(q['position'][k]<b['position'][k]+b['dims'][k] and q['position'][k]+q['dims'][k]>b['position'][k] for k in range(3) if k!=a)])
    if lower<b['position'][a]:b['position'][a]=lower;changed=True
  if not changed:return boxes
def peel(boxes):
 placed=[];rest=boxes[:]
 while rest:
  ready=[b for b in rest if all(b['position'][a]==0 or any(q['position'][a]+q['dims'][a]==b['position'][a] and all(q['position'][k]<b['position'][k]+b['dims'][k] and q['position'][k]+q['dims'][k]>b['position'][k] for k in range(3) if k!=a) for q in placed) for a in range(3))]
  if not ready:return None
  placed.extend(ready);rest=[b for b in rest if b not in ready]
 return [b['customer'] for b in placed]

def read_input(path):
 cap,records,planar=read_records(path)
 return dict(planar=planar,containers={'1':cap},items={str(r[0]):r[1:4] for r in records},revenues={str(r[0]):r[4] for r in records}),[r[0] for r in records]

def encode(data,ids,packing,deadline):
 boxes=copy.deepcopy(packing);rng=random.Random(1);n=len(ids);index={v:i for i,v in enumerate(ids)}
 for attempt in range(100):
  if time.monotonic()>=deadline:return None
  if attempt:rng.shuffle(boxes)
  packed=compact(boxes,tuple(itertools.permutations(range(3)))[attempt%6]);order=peel(packed)
  if order is None:continue
  assigned=[0]*n;orientation=[0]*n;anchors=[[0,0,0] for _ in ids]
  for b in packed:
   i=index[b['customer']];assigned[i]=1;anchors[i]=b['position'];orientation[i]=orientations(data['items'][str(b['customer'])],data.get('planar',False)).index(tuple(b['dims']))
  return assigned+[index[i] for i in order]+[index[i] for i in ids if i not in order]+orientation+sum(anchors,[])
 return None

def exchange_trials(data,packing,choices,cursor,seed,deadline,retry_unknown=False):
 """Screen two ranked exchanges; optionally retry UNKNOWNs before advancing.
 UNKNOWN means unresolved, never infeasible. Retried searches restart with the
 same CP seed and a larger allowance, changing budget rather than randomization.
 """
 trials=[];pending=[];best=None
 for offset in range(min(2,len(choices))):
  now=time.monotonic()
  if now>=deadline:break
  index=(cursor+offset)%len(choices);candidate=choices[index]
  allowance=min(5.,deadline-now) if retry_unknown else (deadline-now)/(2-offset)
  trial=solve_fixed(data,packing,candidate['target'],10,min(deadline,now+allowance),seed)
  trial.update(candidate=candidate,phase='screen',candidate_rank=index,solve_allowance_seconds=allowance);trials.append(trial)
  if 'packing' in trial:best=trial;break
  if retry_unknown and trial['status']=='UNKNOWN':pending.append((index,candidate))
 if best is None and retry_unknown:
  # Prioritize the larger payoff among the two highly ranked unresolved moves.
  for index,candidate in sorted(pending,key=lambda pair:(-pair[1]['gain'],pair[0])):
   now=time.monotonic()
   if now>=deadline:break
   allowance=min(25.,deadline-now)
   trial=solve_fixed(data,packing,candidate['target'],10,min(deadline,now+allowance),seed)
   trial.update(candidate=candidate,phase='retry',candidate_rank=index,solve_allowance_seconds=allowance);trials.append(trial)
   if 'packing' in trial:best=trial;break
 return best,trials

def main():
 input_path,request_path,response_path,deadline_arg=sys.argv[1:];deadline=float(deadline_arg)
 data,ids=read_input(input_path);request=json.loads(Path(request_path).read_text());packing=request['packing'];initial=request['profit'];trials=[];best=None
 # Reserve 250 ms for conversion and output; the C parent also enforces the hard deadline.
 solve_deadline=deadline-.25;seed=int(request['seed']%2147483647)
 if request['mode']=='exchange':
  choices=candidates(data,packing)
  best,trials=exchange_trials(data,packing,choices,request['cursor'],seed,solve_deadline,request.get('retry_unknown',False))
 else:
  if time.monotonic()<solve_deadline:
   trial=solve_optional(data,packing,12,solve_deadline,seed);trials.append(trial)
   if trial.get('profit',0)>initial:best=trial
 state=encode(data,ids,best['packing'],deadline) if best else None
 record=dict(request=request,trials=trials,encoded=state is not None,finished_monotonic=time.monotonic())
 Path(response_path+'.json').write_text(json.dumps(record)+'\n')
 # Atomic response, then process exit; C independently validates state and decoded packing.
 payload='0\n' if state is None else str(best['profit'])+' '+' '.join(map(str,state))+'\n'
 Path(response_path+'.tmp').write_text(payload);os.replace(response_path+'.tmp',response_path)
if __name__=='__main__':main()
