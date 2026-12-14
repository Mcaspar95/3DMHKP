"""Frozen-model, serial 1-versus-3-worker benchmark; one repeat, 3600 seconds."""
import csv, hashlib, json, math, os, platform, statistics, subprocess, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from packing_bounds import exact
from integrated import solve
from ortools.sat.python import cp_model as cp
import ortools
NAMES = ['ep3-40-U-R-90']
LIMIT = 3600
TARGETS = {'ep3-40-U-R-90': 362747}

def now(): return datetime.now(timezone.utc).isoformat()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, value):
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(value, indent=2) + '\n'); t.replace(p)
def load(name):
    with (ROOT/'inputs'/f'{name}.3kp').open() as f: rows = list(csv.reader(f))
    return dict(name=name, container=list(map(int, rows[0][1:4])), allow_rotations=False,
                items=[dict(id=r[1], dimensions=list(map(int,r[2:5])), profit=int(r[5]), copies=int(r[6])) for r in rows[1:] if r])

def prepare():
    prior=ROOT.parent/'cpsat_workers_40_fixed_20261128'
    for name in NAMES:
        for suffix in ('.textproto','.json'):
            assert digest(ROOT/'models'/(name+suffix))==digest(prior/'models'/(name+suffix))
        assert digest(ROOT/'inputs'/(name+'.3kp'))==digest(prior/'inputs'/(name+'.3kp'))


def one(name, workers, repeat):
    key = f'{name}.w{workers}.r{repeat}'
    meta = json.loads((ROOT/'models'/f'{name}.json').read_text())
    path = ROOT/'models'/f'{name}.textproto'
    assert digest(path) == meta['model_sha256']
    model = cp.CpModel(); assert model.proto.parse_text_format(path.read_text())
    assert not model.validate(), model.validate()
    variables = {v.name: model.get_int_var_from_proto_index(i) for i,v in enumerate(model.proto.variables)}
    payload = exact.prepare(load(name)); n = len(payload['items'])
    state = dict(lower_bound=meta['lower_bound'], upper_bound=meta['upper_bound'])
    best = meta['initial_packing']; events = []; logs = []; lock = threading.Lock()
    assert exact.validate_packing(payload,best) == state['lower_bound']
    solver = cp.CpSolver(); solver.parameters.num_workers=workers
    solver.parameters.random_seed=0; solver.parameters.max_time_in_seconds=LIMIT
    solver.parameters.log_search_progress=True; solver.parameters.log_to_stdout=False
    solver.log_callback=logs.append
    started=time.perf_counter(); cpu_started=time.process_time(); last_write=-1.0
    live=(ROOT/'logs'/f'{key}.events.jsonl').open('w',buffering=1)
    stop_heartbeat=threading.Event()
    def emit(kind, force=False):
        nonlocal last_write
        elapsed=time.perf_counter()-started
        events.append(dict(event=kind, elapsed=elapsed, **state))
        live.write(json.dumps(events[-1])+'\n')
        write(ROOT/'checkpoints'/f'{key}.json',dict(name=name,workers=workers,repeat=repeat,elapsed=elapsed,packing=best,model_sha256=meta['model_sha256'],**state))
        if force or elapsed-last_write>=1:
            write(ROOT/'current.json',dict(key=key,workers=workers,repeat=repeat,pid=os.getpid(),updated_utc=now(),**events[-1]))
            last_write=elapsed
    def packing(reader):
        return [dict(item=i,position=[int(reader.value(variables[f'p{i}_{k}'])) for k in range(3)],
                     dimensions=list(payload['items'][i][0])) for i in range(n) if reader.value(variables[f'x{i}'])]
    class Callback(cp.CpSolverSolutionCallback):
        def on_solution_callback(self):
            nonlocal best
            with lock:
                p=packing(self); value=exact.validate_packing(payload,p)
                state['upper_bound']=min(state['upper_bound'],math.ceil(self.best_objective_bound))
                if value>state['lower_bound']:
                    best=p;state['lower_bound']=value;emit('incumbent')
    def bound(value):
        with lock:
            value=math.ceil(value)
            if value<state['upper_bound']:
                assert value>=state['lower_bound']
                state['upper_bound']=value;emit('bound')
    solver.best_bound_callback=bound
    def heartbeat():
        while not stop_heartbeat.wait(30):
            with lock:
                write(ROOT/'current.json',dict(key=key,workers=workers,repeat=repeat,pid=os.getpid(),updated_utc=now(),event='heartbeat',elapsed=time.perf_counter()-started,**state))
    emit('started',True)
    monitor=threading.Thread(target=heartbeat,daemon=True);monitor.start()
    try:
        status=solver.solve(model,Callback())
    finally:
        stop_heartbeat.set();monitor.join()

    cpu=time.process_time()-cpu_started
    assert status not in (cp.MODEL_INVALID,cp.INFEASIBLE),solver.response_stats()
    if status in (cp.OPTIMAL,cp.FEASIBLE):
        p=packing(solver);v=exact.validate_packing(payload,p)
        if v>state['lower_bound']:best=p;state['lower_bound']=v
        state['upper_bound']=min(state['upper_bound'],math.ceil(solver.best_objective_bound))
    if status==cp.OPTIMAL:state['upper_bound']=state['lower_bound']
    assert exact.validate_packing(payload,best)==state['lower_bound']<=state['upper_bound']
    emit('finished',True)
    live.close()
    result=dict(name=name,key=key,workers=workers,repeat=repeat,seed=0,
                status=solver.status_name(status),**state,packing=best,initial_packing=meta['initial_packing'],
                model_sha256=meta['model_sha256'],events=events,solver_seconds=solver.wall_time,
                cpu_seconds=cpu,deterministic_time=solver.response_proto.deterministic_time,
                gap=(state['upper_bound']-state['lower_bound'])/state['lower_bound'],
                target=TARGETS[name],target_seconds=next((e['elapsed'] for e in events if e['lower_bound']>=TARGETS[name]),None),
                validated=True,completed_utc=now())
    (ROOT/'logs'/f'{key}.log').write_text('\n'.join(logs))
    write(ROOT/'runs'/f'{key}.json',result)

def collect():
    rows=[json.loads(p.read_text()) for p in sorted((ROOT/'runs').glob('*.json'))]
    write(ROOT/'results.json',rows)
    summary=[]
    for name in NAMES:
        own=[r for r in rows if r['name']==name]
        if own:
            assert len({r['model_sha256'] for r in own})==1
            assert len({json.dumps(r['initial_packing'],sort_keys=True) for r in own})==1
        for w in (1,3):
            group=[r for r in own if r['workers']==w]
            if group:
                hits=[r['target_seconds'] for r in group if r['target_seconds'] is not None]
                summary.append(dict(name=name,workers=w,repeats=len(group),optimal=sum(r['status']=='OPTIMAL' for r in group),
                    lower_bounds=[r['lower_bound'] for r in group],upper_bounds=[r['upper_bound'] for r in group],
                    median_gap_percent=100*statistics.median(r['gap'] for r in group),
                    median_cpu_seconds=statistics.median(r['cpu_seconds'] for r in group),
                    target=TARGETS[name],target_hits=len(hits),target_seconds=[r['target_seconds'] for r in group],
                    median_target_seconds=statistics.median(hits) if len(hits)==len(group) else None))
    write(ROOT/'summary.json',summary)
    return rows,summary

def main():
    if len(sys.argv)>1:
        one(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]));return
    assert not list((ROOT/'runs').glob('*.json'))
    prepare()
    schedule=[]
    for rep in (1,):
        for index,name in enumerate(NAMES):
            order=(1,3) if (rep+index)%2 else (3,1)
            schedule.extend(dict(name=name,workers=w,repeat=rep) for w in order)
    sources=[ROOT/'run.py',ROOT/'integrated.py',*(ROOT/'src').rglob('*.py'),*(ROOT/'inputs').glob('*'),*(ROOT/'models').glob('*')]
    write(ROOT/'protocol.json',dict(started_utc=now(),python=platform.python_version(),ortools=ortools.__version__,
        architecture=platform.machine(),cpu_report='Apple M4 (Virtual), 4 physical and 4 logical CPUs exposed',
        workers=[1,3],repeats=1,seed=0,solver_seconds_limit=LIMIT,concurrent_solves=1,schedule=schedule,
        model='Integrated fixed-orientation model, full bound stack; same builder as 20-box benchmark',
        initialization='Reload exact frozen model, cold greedy packing and volume bound from the earlier 180-second benchmark; neither run imports later solutions or bounds',
        targets=TARGETS,target_provenance='Incumbents from earlier 300-second cold integrated runs; comparison targets only, never supplied as hints or bounds',
        metrics='Time to proof if solved; otherwise gap at equal wall time and time to predeclared incumbent target; never label timeout ratios as speedup',
        caveats=['One run per worker count; results are a case study, not a statistical performance estimate','Parallel solver not deterministic even with fixed seed','Worker count changes portfolio composition'],
        sha256={str(p.relative_to(ROOT)):digest(p) for p in sources}))
    try:
        for i,item in enumerate(schedule):
            write(ROOT/'status.json',dict(state='running',completed_runs=i,total_runs=len(schedule),current=item,updated_utc=now(),pid=os.getpid()))
            print('START',i+1,len(schedule),item,flush=True)
            subprocess.run([sys.executable,str(ROOT/'run.py'),item['name'],str(item['workers']),str(item['repeat'])],check=True)
            rows,summary=collect();r=next(r for r in rows if r['name']==item['name'] and r['workers']==item['workers'] and r['repeat']==item['repeat'])
            print('DONE',r['key'],r['status'],r['lower_bound'],r['upper_bound'],'target_seconds',r['target_seconds'],flush=True)
        rows,summary=collect()
        write(ROOT/'status.json',dict(state='complete',completed_runs=len(rows),total_runs=len(schedule),updated_utc=now()))
        (ROOT/'report.txt').write_text('40-box CP-SAT comparison: 1 versus 3 workers\nOne run per setting, 3600 seconds per solve; identical frozen models and hints.\nGap = (UB-LB)/LB. Target times measure incumbent quality, not proof of optimality.\n\n'+json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary,indent=2),flush=True)
    except BaseException as e:
        rows,_=collect();write(ROOT/'status.json',dict(state='failed',error=repr(e),completed_runs=len(rows),updated_utc=now()));raise

if __name__=='__main__': main()
