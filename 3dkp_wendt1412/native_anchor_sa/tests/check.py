import importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import repair_worker as w
from audit import audit_run
out=Path(tempfile.mkdtemp(prefix='anchor-retry-check-'));checks=[]
def run(args):return subprocess.run(list(map(str,args)),check=True,capture_output=True,text=True)
# Unit tests exercise status interpretation, larger allowances, retry ordering and clipping.
choices=[dict(target=[1],gain=71),dict(target=[2],gain=1741)]
real_clock=w.time.monotonic;real_solve=w.solve_fixed
for scenario,statuses,retry,deadline,expected in [
 ('larger_gain_first',['UNKNOWN','UNKNOWN','OPTIMAL'],True,160,[([1],5),([2],5),([2],25)]),
 ('never_retry_infeasible',['INFEASIBLE','UNKNOWN','OPTIMAL'],True,160,[([1],5),([2],5),([2],25)]),
 ('screen_success',['OPTIMAL'],True,160,[([1],5)]),
 ('old_mode',['UNKNOWN','UNKNOWN'],False,110,[([1],5),([2],5)]),
 ('clipped_retry',['UNKNOWN','UNKNOWN','UNKNOWN'],True,122,[([1],5),([2],5),([2],12)]),
 ('both_retried',['UNKNOWN']*4,True,160,[([1],5),([2],5),([2],25),([1],25)])]:
 now=[100.];seen=[];statuses=iter(statuses)
 w.time.monotonic=lambda:now[0]
 def fake(data,packing,target,limit,end,seed):
  status=next(statuses);seen.append((target,end-now[0]));now[0]=end
  row=dict(status=status,seconds=seen[-1][1])
  if status=='OPTIMAL':row.update(packing=[],profit=1)
  return row
 w.solve_fixed=fake
 best,trials=w.exchange_trials({},[],choices,0,3,deadline,retry)
 assert seen==expected,(scenario,seen,expected);checks.append(scenario)
w.time.monotonic=real_clock;w.solve_fixed=real_solve
# The repair model must use the same planar orientation indices as the C importer.
rect=out/'rectangle.txt'
rect.write_text('1 8 5\n17 5 8 42\n')
data,ids=w.read_input(rect)
deadline=w.time.monotonic()+5
repaired=w.solve_fixed(data,[],ids,0,deadline,1)
assert repaired['profit']==42
assert w.encode(data,ids,repaired['packing'],deadline)==[1,0,1,0,0,0]
checks.append('planar_rotation_roundtrip')
# Complete disabled-mode RNG/state trajectories must still match the old engine.
run(['cc','-O3','-std=c99','-Wall','-Wextra','-Werror','-ffp-contract=off',R/'previous/src/anchor_sa.c','-lm','-o',out/'previous'])
for seed in (1,2,3):
 paths=[]
 for tag,exe in [('old',out/'previous'),('new',R/'anchor_sa')]:
  p=out/f'{tag}_{seed}';paths.append(p)
  run([exe,'--input',R/'inputs/ep3-20-L-C-90.txt','--output',p,'--seed',seed,'--iterations',5000,'--trace','--cooling-rate',.998])
 assert (paths[0]/'trace.jsonl').read_bytes()==(paths[1]/'trace.jsonl').read_bytes()
# Accelerated trigger solely for integration testing; production schedule is unchanged.
s=(R/'src/anchor_sa.c').read_text().replace('exchange.next=120.','exchange.next=0.').replace('elapsed-exchange.last_best>=30.','elapsed-exchange.last_best>=.01')
(out/'smoke.c').write_text(s);run(['cc','-O1','-g','-std=c99','-Wall','-Wextra','-Werror','-fsanitize=address,undefined','-I'+str(R/'src'),out/'smoke.c','-lm','-o',out/'smoke'])
fixture=json.loads((R/'tests/import_fixture.json').read_text());q=fixture['state'];payload=str(fixture['profit'])+' '+' '.join(map(str,q['assignment']+q['order']+q['orientations']+sum(q['anchors'],[])))+'\n'
rows=[]
for mode in ('commit','late','real'):
 worker=out/f'{mode}.py';code='import sys,time,json\nfrom pathlib import Path\nassert json.loads(Path(sys.argv[2]).read_text())["retry_unknown"]\n'
 if mode in ('commit','late'):code+='Path(sys.argv[3]).write_text('+repr(payload)+')\n'
 if mode=='late':code+='time.sleep(30)\n'
 worker.write_text(code);p=out/mode
 run([out/'smoke','--input',R/'inputs/ep3-20-L-C-90.txt','--output',p,'--seed',1,'--seconds',3,'--repair-python',sys.executable,'--repair-worker',R/'repair_worker.py' if mode=='real' else worker,'--repair-retries'])
 a=audit_run(p,R/'inputs/ep3-20-L-C-90.txt',3);r=json.loads((p/'result.json').read_text());assert r['repair_retries'] and r['repair_calls']>=1 and r['repair_wall_seconds']<1.05 and r['elapsed_seconds']<3.2
 if mode=='commit':assert r['repair_successes']==1 and r['revenue']==56360
 if mode=='late':assert r['repair_successes']==0 and r['repair_timeouts']==1 and r['repair_wall_seconds']>=.9
 rows.append(dict(mode=mode,profit=r['revenue'],repair_wall=r['repair_wall_seconds'],timeouts=r['repair_timeouts']))
result=dict(status='passed',unit_scenarios=checks,trajectory_cases=3,trajectory_steps=5000,sanitized_integration=rows,cooling_replays=3,work=str(out))
(R/'tests/results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
