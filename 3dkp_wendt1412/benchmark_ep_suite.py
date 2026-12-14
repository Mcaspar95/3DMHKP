"""Checkpointed paired guidance comparison over all 60 journal instances."""
import argparse
import concurrent.futures as cf
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
from benchmark_ep_guided import atomic
from ep_paper_sa import ROOT, encode, load_instance, validate_record, verify_source


def now():
    return datetime.now(timezone.utc).isoformat()


def summarize(run, rows, names, seeds, final=False):
    indexed={(r['instance'], r['seed'], r['variant']):r for r in rows}
    lines=['# Egeblad–Pisinger: random versus 80% guided SA', '',
           'Fixed orientations; shaded decoder; relative-loss geometric cooling 0.02 → 0.0001.',
           'Only completed seed pairs enter comparisons. Positive differences favor guidance.', '',
           '| Instance | Pairs | Random best | Guided best | Random mean | Guided mean | Change | Guided W/T/L |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    stats=[]
    for name in names:
        pairs=[(indexed[name,s,'random'],indexed[name,s,'guided80']) for s in range(1,seeds+1)
               if (name,s,'random') in indexed and (name,s,'guided80') in indexed]
        if not pairs:
            continue
        a=[x['objective'] for x,y in pairs]; b=[y['objective'] for x,y in pairs]
        assert all(x['initial_objective']==y['initial_objective'] for x,y in pairs)
        ma,mb=statistics.mean(a),statistics.mean(b)
        wins=sum(y>x for x,y in zip(a,b)); ties=sum(x==y for x,y in zip(a,b))
        entry=dict(instance=name,pairs=len(pairs),random_mean=ma,guided_mean=mb,
                   change_percent=100*(mb/ma-1),wins=wins,ties=ties,losses=len(pairs)-wins-ties)
        if final:
            rng=random.Random(20261102)
            diffs=[y-x for x,y in zip(a,b)]
            boot=sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(10000))
            entry['paired_mean_difference_95pct_bootstrap']=[boot[250],boot[9749]]
        stats.append(entry)
        lines.append(f'| {name} | {len(pairs)} | {max(a):,} | {max(b):,} | {ma:,.1f} | {mb:,.1f} | {entry["change_percent"]:+.2f}% | {wins}/{ties}/{len(pairs)-wins-ties} |')
    if stats:
        lines += ['', f'Equal-weight mean of per-instance percentage changes: {statistics.mean(x["change_percent"] for x in stats):+.3f}%.',
                  f'Instances with higher/tied/lower guided means: {sum(x["change_percent"]>0 for x in stats)}/{sum(x["change_percent"]==0 for x in stats)}/{sum(x["change_percent"]<0 for x in stats)}.',
                  '', 'Partial summaries may contain unequal numbers of pairs. All returned packings independently validated.',
                  'Final summary.json includes paired bootstrap intervals per instance (exploratory; no multiple-comparison correction).']
    temp=run/'RESULTS.tmp';temp.write_text('\n'.join(lines)+'\n');temp.replace(run/'RESULTS.md')
    atomic(run/'summary.json',dict(final=final,instances=stats))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=300)
    p.add_argument('--seeds',type=int,default=20)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args()
    if args.seconds<=0 or args.seeds<1 or args.workers<1:
        p.error('positive budgets required')
    run=args.run_dir.resolve();run.mkdir(parents=True,exist_ok=False)
    snap=run/'source_snapshot';snap.mkdir()
    for name in ['benchmark_ep_suite.py','benchmark_ep_guided.py','ep_guided_sa.cpp','ep_paper_sa.py','instance_io.py','metaheuristics.py','rotation_policy.py']:
        shutil.copy2(ROOT/name,snap/name)
    inputs=run/'inputs';inputs.mkdir()
    records=run/'runs';records.mkdir()
    binary=run/'solver'
    subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra',str(snap/'ep_guided_sa.cpp'),'-o',str(binary)],check=True)
    paths=sorted((ROOT/'instances/Pisinger_Egeblad_09').glob('*.3kp'))
    assert len(paths)==60
    problems={};inventory=[]
    for source in paths:
        path=source.with_suffix('.json');inst=load_instance(path,m=1,gamma=0)
        verify_source(inst,source)
        payload=encode(inst)
        relaxation=json.loads(subprocess.check_output([str(binary),'relax'],input=payload,text=True))
        assert 0<len(inst['items'])<=64 and relaxation['n1']>0
        for original in [source,path]:shutil.copy2(original,inputs/original.name)
        problems[source.stem]=(inst,payload,relaxation)
        inventory.append(dict(name=source.stem,items=len(inst['items']),relaxation=relaxation,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        # Exercise both proposals and independent decoding for every instance.
        initial=[]
        for prob in [0,0.8]:
            r=json.loads(subprocess.check_output([str(binary),'search','1','1',str(relaxation['n1']),'7','1','2000',str(prob),'0.02','0.0001'],input=payload,text=True))
            validate_record(inst,r,True);initial.append(r['initial_objective'])
        assert initial[0]==initial[1]
    atomic(run/'manifest.json',dict(created=now(),instances=inventory,seconds=args.seconds,seeds=args.seeds,
           workers=args.workers,rotations=False,start_temperature=.02,end_temperature=.0001,
           guidance_probability=.8,preflight='all 60 source files verified; both variants validated',
           solver_sha256=hashlib.sha256((snap/'ep_guided_sa.cpp').read_bytes()).hexdigest(),
           planned_runs=120*args.seeds,ordering='seed-major; shuffled instance order per seed; alternating variant order'))
    if args.preflight_only:
        atomic(run/'status.json',dict(status='preflight_complete'));return
    tasks=[]
    for seed in range(1,args.seeds+1):
        names=list(problems);random.Random(seed).shuffle(names)
        for name in names:
            variants=[('random',0),('guided80',.8)]
            if seed%2==0:variants.reverse()
            tasks.extend((name,seed,v,prob) for v,prob in variants)
    rows=[];started=now()
    def worker(task):
        name,seed,variant,prob=task
        inst,payload,relaxation=problems[name]
        r=json.loads(subprocess.check_output([str(binary),'search',str(args.seconds),str(seed),str(relaxation['n1']),'7','1','0',str(prob),'0.02','0.0001'],input=payload,text=True))
        validate_record(inst,r,True)
        assert sum(b[0] for b in r['acceptance_bins'])==r['steps']
        assert sum(b[2] for b in r['acceptance_bins'])==r['accepted_worse']
        r.update(instance=name,seed=seed,variant=variant)
        atomic(records/f'{name}.seed{seed}.{variant}.json',r)
        return {k:v for k,v in r.items() if k not in ['positions','binding','genome','inside','history','acceptance_bins']}
    def status(state,active,error=None):
        atomic(run/'status.json',dict(status=state,completed=len(rows),total=len(tasks),started=started,
              updated=now(),active=list(active),error=error))
    try:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending=iter(tasks);active={}
            for _ in range(min(args.workers,len(tasks))):
                task=next(pending);active[executor.submit(worker,task)]=task
            status('running',active.values())
            while active:
                done,_=cf.wait(active,timeout=30,return_when=cf.FIRST_COMPLETED)
                for future in done:
                    active.pop(future);r=future.result();rows.append(r)
                    print(json.dumps(r),flush=True)
                    task=next(pending,None)
                    if task:active[executor.submit(worker,task)]=task
                if done:
                    atomic(run/'results.json',dict(results=rows))
                    summarize(run,rows,sorted(problems),args.seeds)
                status('running',active.values())
        summarize(run,rows,sorted(problems),args.seeds,final=True)
        status('complete',[])
    except BaseException as exc:
        status('failed',[],str(exc));raise


if __name__=='__main__':main()
