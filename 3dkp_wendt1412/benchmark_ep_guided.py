"""Paired equal-time slow-SA versus guided slow-SA experiment on a fixed-orientation instance."""
import argparse
import concurrent.futures as cf
from datetime import datetime, timezone
import hashlib
import json
import math
import random
from pathlib import Path
import statistics
import subprocess
from ep_paper_sa import INSTANCE, ROOT, encode, load_instance, validate_record, verify_source


def atomic(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n')
    temp.replace(path)


def report(rows,metadata):
    lines=[f"# Slower annealing and critical-path guidance on {metadata['instance']}",'',
        f"{metadata['seeds']} paired seeds; {metadata['seconds_per_run']:g} seconds per run; {metadata['workers']} workers.",
        'Shaded decoder, fixed orientations; relative-current-profit loss; geometric temperature 0.02 to 0.0001.','',
        '| Variant | Best | Mean | Worst | Mean moves | Accepted worsening moves |',
        '|---|---:|---:|---:|---:|---:|']
    groups={v:sorted([r for r in rows if r['variant']==v],key=lambda r:r['seed']) for v in ['slow_random','slow_guided80']}
    for variant,group in groups.items():
        values=[r['objective'] for r in group]
        lines.append(f"| {variant} | {max(values):,} | {statistics.mean(values):,.1f} | {min(values):,} | {statistics.mean(r['steps'] for r in group):,.0f} | {sum(r['accepted_worse'] for r in group):,} |")
    a,b=groups.values()
    assert [r['seed'] for r in a]==[r['seed'] for r in b]
    assert all(x['initial_objective']==y['initial_objective'] for x,y in zip(a,b))
    wins=sum(y['objective']>x['objective'] for x,y in zip(a,b))
    ties=sum(y['objective']==x['objective'] for x,y in zip(a,b))
    change=100*(statistics.mean(r['objective'] for r in b)/statistics.mean(r['objective'] for r in a)-1)
    differences=[y['objective']-x['objective'] for x,y in zip(a,b)]
    rng=random.Random(20261102)
    bootstrap=sorted(statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(20000))
    non_ties=len(a)-ties
    sign_p=min(1.0,2*sum(math.comb(non_ties,k) for k in range(min(wins,non_ties-wins)+1))/2**non_ties)
    lines+=['',f'Guided wins/ties/losses: {wins}/{ties}/{len(a)-wins-ties}. Mean profit difference: {change:+.2f}%.','',
        f'Paired mean difference (guided minus random): {statistics.mean(differences):+,.2f}; paired bootstrap 95% percentile interval: [{bootstrap[500]:+,.2f}, {bootstrap[19499]:+,.2f}] (20,000 resamples).',
        f'Two-sided exact sign-test p-value, excluding ties: {sign_p:.4g}. These are exploratory summaries; additional seeds were requested after inspecting the first batch.', '',
        'The random-versus-guided comparison above uses matched budgets, cooling schedules and initial states.',
        '', 'All output packings independently decoded and validated. This slower schedule was specified before the pilot, not selected by maximizing pilot scores. This is an optimization heuristic; the state-dependent guided proposal has no Metropolis–Hastings correction.']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--instance',type=Path,default=INSTANCE)
    parser.add_argument('--seconds',type=float,default=600)
    parser.add_argument('--seeds',type=int,default=10)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--extend-from',type=Path,help='Reuse validated results from a compatible earlier batch')
    args=parser.parse_args()
    if args.seeds<1 or args.workers<1 or not math.isfinite(args.seconds) or args.seconds<=0:
        parser.error('Positive budgets and worker count required')
    run=args.run_dir.resolve();run.mkdir(parents=True,exist_ok=True)
    if (run/'results.json').exists():raise FileExistsError('Results already exist')
    binary=run/'ep_guided_solver'
    subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra',str(ROOT/'ep_guided_sa.cpp'),'-o',str(binary)],check=True)
    instance_path=args.instance.resolve()
    instance=load_instance(instance_path,m=1,gamma=0)
    if instance_path.with_suffix('.3kp').exists():
        verify_source(instance,instance_path.with_suffix('.3kp'))
    payload=encode(instance)
    relaxation=json.loads(subprocess.check_output([str(binary),'relax'],input=payload,text=True))
    metadata=dict(instance=instance_path.name,relaxation=relaxation,seconds_per_run=args.seconds,seeds=args.seeds,workers=args.workers,
        start_temperature=0.02,end_temperature=0.0001,shaded=True,rotations=False,
        source_sha256=hashlib.sha256((ROOT/'ep_guided_sa.cpp').read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(instance_path.read_bytes()).hexdigest(),
        acceptance_bin_columns=['proposed','worse_proposed','worse_accepted','guided'],
        guidance='binding predecessor paths in shaded decoder; profit/(1+normalized excess) targets; 80% guided',
        budget='wall time; concurrency may reduce moves per run')
    rows=[]
    if args.extend_from:
        previous=json.loads(args.extend_from.read_text())
        for key in metadata:
            if key not in ('seeds','workers') and previous['metadata'].get(key)!=metadata[key]:
                raise ValueError(f'Incompatible previous metadata: {key}')
        seen=set()
        for row in previous['results']:
            key=(row['seed'],row['variant'])
            if key in seen or not 1<=row['seed']<=args.seeds or row['variant'] not in ('slow_random','slow_guided80'):
                raise ValueError(f'Invalid previous run: {key}')
            validate_record(instance,row,True)
            seen.add(key)
            rows.append(row)
        metadata['extended_from']=str(args.extend_from.resolve())
        metadata['reused_runs']=len(rows)
    completed={(r['seed'],r['variant']) for r in rows}
    tasks=[]
    for seed in range(1,args.seeds+1):
        variants=[('slow_random',0),('slow_guided80',0.8)]
        if seed%2==0:variants.reverse()
        tasks.extend((seed,v,p) for v,p in variants if (seed,v) not in completed)
    started=datetime.now(timezone.utc).isoformat()
    def worker(task):
        seed,variant,probability=task
        result=json.loads(subprocess.check_output([str(binary),'search',str(args.seconds),str(seed),str(relaxation['n1']),'7','1','0',str(probability),'0.02','0.0001'],input=payload,text=True))
        validate_record(instance,result,True)
        bins=result['acceptance_bins']
        assert sum(b[0] for b in bins)==result['steps']
        assert sum(b[2] for b in bins)==result['accepted_worse']
        assert sum(b[3] for b in bins)==result['guided_moves']
        result.update(seed=seed,variant=variant)
        return result
    def save(active,state):
        atomic(run/'results.json',dict(metadata=metadata,results=sorted(rows,key=lambda r:(r['seed'],r['variant']))))
        atomic(run/'results.status.json',dict(status=state,completed=len(rows),total=2*args.seeds,workers=args.workers,
            active_runs=[dict(seed=t[0],variant=t[1]) for t in active],
            started_utc=started,updated_utc=datetime.now(timezone.utc).isoformat()))
    try:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending=iter(tasks);active={}
            for _ in range(min(args.workers,len(tasks))):
                t=next(pending);active[executor.submit(worker,t)]=t
            save(active.values(),'running')
            while active:
                done,_=cf.wait(active,timeout=1,return_when=cf.FIRST_COMPLETED)
                for future in done:
                    active.pop(future);result=future.result();rows.append(result)
                    print(json.dumps({k:v for k,v in result.items() if k not in ['positions','binding','genome','inside','history','acceptance_bins']}),flush=True)
                    t=next(pending,None)
                    if t is not None:active[executor.submit(worker,t)]=t
                save(active.values(),'running' if active else 'validating_report')
        (run/'RESULTS.md').write_text(report(rows,metadata))
        save([],'complete')
    except BaseException as exc:
        atomic(run/'results.status.json',dict(status='failed',completed=len(rows),total=len(tasks),error=str(exc)))
        raise


if __name__=='__main__':main()
