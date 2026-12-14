"""Mac mini queue: 20 boxes, then 40, then 60; one CP-SAT worker per instance."""
import argparse,csv,hashlib,json,multiprocessing,os,platform,sys,time
from concurrent.futures import ProcessPoolExecutor,wait
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from packing_bounds import exact
from rotating import solve
import ortools

def now():return datetime.now(timezone.utc).isoformat()
def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def load(name):
    with (ROOT/'inputs'/f'{name}.3kp').open() as f:rows=list(csv.reader(f))
    return dict(name=name,container=list(map(int,rows[0][1:4])),allow_rotations=True,
        items=[dict(id=r[1],dimensions=list(map(int,r[2:5])),profit=int(r[5]),copies=int(r[6])) for r in rows[1:] if r])
def memory_weight(name):
    payload=exact.prepare(load(name))
    if all(len(exact.orientations(a,payload['container'],True))==1 for a,_ in payload['items']):return 1
    return {20:3,40:5,60:10}[int(name.split('-')[1])]
def run_one(name,seconds):
    def progress(event):
        write(ROOT/'runs'/f'{name}.status.json',dict(name=name,state='running',pid=os.getpid(),solver_workers=1,updated_utc=now(),progress=event))
    try:
        with (ROOT/'logs'/f'{name}.log').open('w',buffering=1) as log:
            result=solve(load(name),seconds=seconds,seed=0,progress=progress,
                checkpoint=lambda r:write(ROOT/'checkpoints'/f'{name}.json',r),
                log_callback=lambda line:log.write(line+'\n'))
        assert exact.validate_packing(exact.prepare(load(name)),result['packing'])==result['lower_bound']
        result.update(method='integrated_rotations',validated=True,completed_utc=now())
        write(ROOT/'runs'/f'{name}.integrated.json',result)
        write(ROOT/'runs'/f'{name}.status.json',dict(name=name,state='complete',status=result['status'],solver_workers=1,updated_utc=now()))
        return result
    except BaseException as e:
        write(ROOT/'runs'/f'{name}.status.json',dict(name=name,state='failed',error=repr(e),updated_utc=now()));raise
def collect(state,phase,concurrency):
    results=[json.loads(p.read_text()) for p in sorted((ROOT/'runs').glob('*.integrated.json'))]
    write(ROOT/'results.json',results)
    statuses=[json.loads(p.read_text()) for p in sorted((ROOT/'runs').glob('*.status.json'))]
    write(ROOT/'status.json',dict(state=state,phase=phase,completed_runs=len(results),total_runs=60,
        concurrent_instances=concurrency,solver_workers=1,updated_utc=now(),instances=statuses))
    summary={}
    for n in (20,40,60):
        own=[r for r in results if r['name'].startswith(f'ep3-{n}-')]
        summary[str(n)]=dict(completed=len(own),total=20,optimal=sum(r['status']=='OPTIMAL' for r in own),
            mean_gap_percent=100*sum(r['gap'] for r in own)/len(own) if own else None)
    write(ROOT/'summary.json',summary)
    return results
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--concurrent',type=int,default=9)
    parser.add_argument('--seconds',type=float,default=3600)
    args=parser.parse_args();assert 1<=args.concurrent<=9 and args.seconds>0
    assert not list((ROOT/'runs').glob('*.json')),'Existing run results must not be overwritten'
    assert json.loads((ROOT/'preflight/validation.json').read_text())['passed'] is True
    phases={n:sorted(p.stem for p in (ROOT/'inputs').glob(f'ep3-{n}-*.3kp')) for n in (20,40,60)}
    assert all(len(names)==20 for names in phases.values())
    weights={name:memory_weight(name) for names in phases.values() for name in names}
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for rel,digest in manifest.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    write(ROOT/'protocol.json',dict(started_utc=now(),rotations=True,orientation_policy='All distinct axis-aligned dimension permutations that fit individually; up to six per item',
        phase_order=[20,40,60],phase_barrier='Every instance of a size must finish before the next size starts',
        max_concurrent_instances=args.concurrent,solver_workers=1,seconds_per_instance=args.seconds,seed=0,
        memory_policy='10 scheduling credits; cube-only models cost 1, rotating 20/40/60-box models cost 3/5/10. Fresh process per instance. At most 3/2/1 genuinely rotating models concurrently; up to 9 small cube-only models. Heavy 60-box smoke test peaked at 6260.5 MiB; reserve headroom on 16 GiB host.',
        memory_weights=weights,
        initialization='Fresh rotation-aware greedy packing and fractional-volume upper bound; no fixed-orientation upper bounds or saved solutions imported',
        model='Integrated integer geometry; orientation variables shared with the full bound stack; exact integer packing validation',
        timing='One-hour total per instance including greedy initialization and model construction; solver receives remaining budget',
        host=platform.node(),python=platform.python_version(),ortools=ortools.__version__,machine=platform.machine(),
        phases=phases,manifest=manifest))
    write(ROOT/'coordinator.json',dict(pid=os.getpid(),started_utc=now()))
    phase=None
    try:
        for phase,names in phases.items():
            print('PHASE START',phase,now(),flush=True)
            collect('running',phase,args.concurrent)
            with ProcessPoolExecutor(max_workers=args.concurrent,mp_context=multiprocessing.get_context('spawn'),max_tasks_per_child=1) as pool:
                pending={};waiting=list(names)
                while pending or waiting:
                    used=sum(weights[name] for name in pending.values())
                    while len(pending)<args.concurrent:
                        name=next((name for name in waiting if used+weights[name]<=10),None)
                        if name is None:break
                        waiting.remove(name);pending[pool.submit(run_one,name,args.seconds)]=name;used+=weights[name]
                        print('START',name,'workers=1','memory_weight='+str(weights[name]),now(),flush=True)
                    assert used<=10 and pending
                    write(ROOT/'scheduler.json',dict(phase=phase,active=list(pending.values()),waiting=waiting,
                        memory_credits_used=used,memory_credits_total=10,solver_workers=1,updated_utc=now()))
                    done,_=wait(pending,timeout=10)
                    for task in done:
                        name=pending.pop(task);result=task.result()
                        print('DONE',name,result['status'],result['lower_bound'],result['upper_bound'],round(result['seconds'],2),flush=True)
                    collect('running',phase,args.concurrent)
            write(ROOT/f'phase_{phase}_complete.json',dict(phase=phase,completed=20,completed_utc=now()))
            print('PHASE COMPLETE',phase,now(),flush=True)
        rows=collect('complete',60,args.concurrent);assert len(rows)==60
        print('COMPLETE',now(),flush=True)
    except BaseException:
        collect('failed',phase,args.concurrent);raise

if __name__=='__main__':main()
