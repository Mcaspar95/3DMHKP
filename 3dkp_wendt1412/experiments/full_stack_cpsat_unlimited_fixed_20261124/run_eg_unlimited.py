"""Four CP-SAT instance jobs, no solve deadlines, priority to unresolved n=20."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments/full_stack_cpsat_unlimited_fixed_20261124'


def save(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def prepare(out):
    out.mkdir(exist_ok=False)
    for name in ('inputs','resume','runs','checkpoints','logs'): (out/name).mkdir()
    base=ROOT/'experiments/full_stack_improved_native_20_fixed_300s_20261124'
    shutil.copytree(base/'src',out/'src',ignore=shutil.ignore_patterns('__pycache__'))
    source=out/'src/packing_bounds/exact.py';s=source.read_text()
    (out/'exact.before.py').write_text(s)
    def replace(old,new):
        nonlocal s
        assert s.count(old)==1,(old,s.count(old))
        s=s.replace(old,new)
    replace("if time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[])",
            "if time_limit is not None and time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[])")
    replace("solver=cp.CpSolver();solver.parameters.max_time_in_seconds=max(.001,float(time_limit))",
            "solver=cp.CpSolver()\n    if time_limit is not None:solver.parameters.max_time_in_seconds=max(.001,float(time_limit))")
    replace('seed=0,progress=None,warm_start=None):','seed=0,progress=None,warm_start=None,resume=None,checkpoint=None):')
    replace('for value in (time_limit,master_seconds,oracle_seconds):',
            'for value in ((master_seconds,oracle_seconds) if time_limit is None else (time_limit,master_seconds,oracle_seconds)):')
    replace('cp=_cp();started=time.perf_counter();deadline=started+time_limit',
            'unlimited=time_limit is None\n    cp=_cp();started=time.perf_counter();deadline=math.inf if unlimited else started+time_limit')
    replace('started+min(2.,time_limit*.1)','started+(2. if unlimited else min(2.,time_limit*.1))')
    replace("events=[];cuts=[];termination='TIME_LIMIT';known=[best]", """events=[];cuts=[];termination='TIME_LIMIT';known=[best]
    if resume is not None:
        if resume['name']!=payload['name'] or resume['rotations']!=payload['allow_rotations']:
            raise ValueError('Resume instance/policy mismatch')
        previous=validate_packing(payload,resume['packing'])
        if previous!=resume['lower_bound']:raise ValueError('Invalid saved incumbent')
        if previous>lower:best,lower=resume['packing'],previous;known=[best]
        upper=min(upper,int(resume['upper_bound']))
        if upper<lower:raise ValueError('Saved upper bound contradicts incumbent')
        cuts=list(resume['cuts'])
        stats['reused_cuts']=len(cuts)
    last_checkpoint=started-30""")
    replace('def emit(kind,**kwargs):\n        event=', 'def emit(kind,**kwargs):\n        nonlocal last_checkpoint\n        event=')
    replace('if progress:progress(event)', """if progress:progress(event)
        if checkpoint and (kind in ('incumbent','proof') or time.perf_counter()-last_checkpoint>=30):
            checkpoint(finish('RUNNING'));last_checkpoint=time.perf_counter()""")
    replace('model.maximize(obj);model.add(obj>=lower+1)', """model.maximize(obj);model.add(obj>=lower+1)
    model.add(obj<=upper)
    for cut in cuts:
        core=cut['items']
        if not core or len(set(core))!=len(core) or any(type(i) is not int or not 0<=i<len(x) for i in core):
            raise ValueError('Invalid saved infeasibility core')
        model.add(sum(x[i] for i in core)<=len(core)-1)""")
    replace('solver=cp.CpSolver();solver.parameters.max_time_in_seconds=max(.001,min(master_budget,deadline-time.perf_counter()))',
            "solver=cp.CpSolver()\n        if not unlimited:solver.parameters.max_time_in_seconds=max(.001,min(master_budget,deadline-time.perf_counter()))")
    replace("if status not in (cp.OPTIMAL,cp.FEASIBLE):\n", "if status not in (cp.OPTIMAL,cp.FEASIBLE):\n            if unlimited:raise RuntimeError('Unlimited CP-SAT master stopped without a verdict')\n")
    replace('oracle=packing_oracle(payload,chosen,min(budget,deadline-t),seed,hints=best)',
            "emit('oracle_started',items=len(chosen))\n            oracle=packing_oracle(payload,chosen,None if unlimited else min(budget,deadline-t),seed,hints=best)")
    replace("if oracle['status']=='UNKNOWN':\n", "if oracle['status']=='UNKNOWN':\n                if unlimited:raise RuntimeError('Unlimited CP-SAT oracle stopped without a verdict')\n")
    source.write_text(s)
    jobs=[]
    for n in (20,40):
        prior=ROOT/f'experiments/full_stack_improved_native_{n}_fixed_300s_20261124'
        results=json.loads((prior/'results.json').read_text())
        unresolved=sorted((r for r in results if r['method']=='cp_sat' and r['status']!='OPTIMAL'),key=lambda r:(r['gap'],r['name']))
        for r in unresolved:
            assert r['rotations'] is False
            name=r['name'];inp=prior/'inputs'/(name+'.3kp')
            digest=hashlib.sha256(inp.read_bytes()).hexdigest();assert digest==r['input_sha256']
            shutil.copy(inp,out/'inputs'/inp.name);save(out/'resume'/(name+'.json'),r)
            jobs.append(dict(name=name,size=n,initial_lower=r['lower_bound'],initial_upper=r['upper_bound'],
                saved_cuts=len(r['cuts']),input_sha256=digest,source=str(prior/'runs'/(name+'.cp_sat.json'))))
    assert sum(j['size']==20 for j in jobs)==3 and sum(j['size']==40 for j in jobs)==16
    shutil.copy(__file__,out/Path(__file__).name)
    save(out/'protocol.json',dict(jobs=jobs,rotations=False,concurrent_instances=4,solver_workers=1,seed=0,
        overall_timeout=None,master_timeout=None,oracle_timeout=None,
        queue_policy='Three unresolved 20-box instances first, then unresolved 40-box instances sorted by previous gap; fill each free slot immediately.',
        resume_policy='Validated saved CP-SAT packing, upper bound, and certified cuts reused. Learned internal CP-SAT search state cannot be restored from the prior completed runs.',
        source_sha256={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}))


def job(folder,entry):
    out=Path(folder);name=entry['name'];sys.path.insert(0,str(out/'src'))
    import packing_bounds.exact as exact
    from packing_bounds import prepare as payload
    import csv
    with (out/'inputs'/(name+'.3kp')).open() as f:rows=[r for r in csv.reader(f) if r]
    data=dict(name=name,container=list(map(int,rows[0][1:4])),allow_rotations=False,
        items=[dict(id=r[1].strip(),dimensions=list(map(int,r[2:5])),profit=int(r[5]),copies=int(r[6])) for r in rows[1:]])
    resume=json.loads((out/'resume'/(name+'.json')).read_text())
    started=datetime.now(timezone.utc).isoformat()
    def progress(event):
        save(out/'runs'/(name+'.status.json'),dict(name=name,state='running',pid=os.getpid(),started_utc=started,
            updated_utc=datetime.now(timezone.utc).isoformat(),progress=event))
    def checkpoint(result):save(out/'checkpoints'/(name+'.json'),result)
    progress(dict(event='starting',lower_bound=resume['lower_bound'],upper_bound=resume['upper_bound']))
    try:
        result=exact.solve_exact(data,time_limit=None,stage='full',seed=0,resume=resume,progress=progress,checkpoint=checkpoint)
        assert result['status']=='OPTIMAL'
        assert exact.validate_packing(payload(data),result['packing'])==result['lower_bound']==result['upper_bound']
        result['input_sha256']=entry['input_sha256'];save(out/'runs'/(name+'.result.json'),result);checkpoint(result)
        save(out/'runs'/(name+'.status.json'),dict(name=name,state='complete',pid=os.getpid(),status='OPTIMAL',
            objective=result['lower_bound'],seconds=result['seconds'],finished_utc=datetime.now(timezone.utc).isoformat()))
        return dict(name=name,status='OPTIMAL',objective=result['lower_bound'],seconds=result['seconds'])
    except BaseException as error:
        save(out/'runs'/(name+'.status.json'),dict(name=name,state='failed',pid=os.getpid(),error=repr(error)))
        raise


def run(out):
    protocol=json.loads((out/'protocol.json').read_text())
    for name,digest in protocol['source_sha256'].items():assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest,name
    assert (out/'validation.json').exists()
    queue=deque(protocol['jobs']);completed=[];errors=[]
    save(out/'coordinator.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    def status(active,state='running'):
        save(out/'status.json',dict(state=state,total=len(protocol['jobs']),completed=completed,errors=errors,
            active=list(active.values()),queued=[j['name'] for j in queue],
            instances=[json.loads(p.read_text()) for p in sorted((out/'runs').glob('*.status.json'))],
            updated_utc=datetime.now(timezone.utc).isoformat()))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        active={}
        while queue and len(active)<4:
            entry=queue.popleft();active[pool.submit(job,str(out),entry)]=entry['name']
        while active:
            status(active);finished,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
            for future in finished:
                name=active.pop(future)
                try:completed.append(future.result())
                except Exception as error:errors.append(dict(name=name,error=repr(error)))
                if queue:
                    entry=queue.popleft();active[pool.submit(job,str(out),entry)]=entry['name']
        status(active,'complete' if not errors else 'finished_with_errors')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    if args.prepare:prepare(args.output.resolve())
    else:run(args.output.resolve())
