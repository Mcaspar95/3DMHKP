"""Factorial EP-60 population/cooperation/rotation experiment with fixed total budgets."""
import argparse
import concurrent.futures as cf
from datetime import datetime,timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
from ep_paper_sa import ROOT,INSTANCE,encode,load_instance,reference_decode,verify_source
from metaheuristics import Placement,Solution,validate_solution


def atomic(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def validate_layout(instance,record,rotations):
    ids=sorted(instance['items']);n=len(ids);dims=record['dimensions'];genome=record['genome']
    assert len(dims)==n and len(genome)==3
    assert all(sorted(seq)==list(range(n)) for seq in genome)
    for i,customer in enumerate(ids):
        allowed=set(itertools.permutations(instance['items'][customer])) if rotations else {tuple(instance['items'][customer])}
        assert tuple(dims[i]) in allowed,(customer,dims[i])
    oriented={**instance,'items':{customer:tuple(dims[i]) for i,customer in enumerate(ids)}}
    assert record['positions']==reference_decode(oriented,genome,True)
    inside=[i for i in genome[1] if all(record['positions'][i][a]+dims[i][a]<=instance['vehicles'][1][a] for a in range(3))]
    assert inside==record['inside']
    placements=[Placement(ids[i],tuple(record['positions'][i]),tuple(dims[i])) for i in inside]
    served=[p.customer for p in placements]
    solution=Solution(record['objective'],record['objective'],0,{1:[0]+served+([0] if served else [])},
        {1:placements},sorted(served),(1,)*n,tuple(genome[1]))
    validate_solution({**instance,'allow_rotations':rotations},solution)
    return solution


def validate_run(instance,row):
    rotations=row['rotations_allowed'];pop=row['population']
    validate_layout(instance,row,rotations)
    assert len(row['final_chains'])==pop and len(row['initial_objectives'])==pop
    for chain in row['final_chains']:
        validate_layout(instance,chain,rotations)
        assert chain['objective']<=row['objective']
    assert sum(c['local_steps'] for c in row['final_chains'])==row['local_steps']
    assert sum(c['accepted'] for c in row['final_chains'])==row['accepted']
    assert row['coop_accepted']<=row['coop_attempts']
    assert row['coop_improved']+row['coop_accepted_worse']<=row['coop_accepted']
    assert row['history'][0][1]==max(row['initial_objectives'])
    assert row['history'][-1][1]==row['objective']
    assert all(a[0]<=b[0] and a[1]<b[1] for a,b in zip(row['history'],row['history'][1:]))
    assert all(len(t['current_profits'])==pop and 1<=t['unique']<=pop and max(t['current_profits'])<=t['best'] for t in row['trace'])
    if not row['cooperate']:assert row['coop_attempts']==0
    if not rotations:assert row['rotation_moves']==0


def label(pop,cooperate,rotations):
    return f'p{pop}_'+('coop' if cooperate else 'independent')+'_'+('rotations' if rotations else 'fixed')


def make_report(rows,meta):
    rotation_settings=sorted({r['rotations_allowed'] for r in rows})
    lines=['# EP-60: cooperative populations and rotations','',
        f"{meta['seeds']} seeds per configuration, {meta['seconds_per_population']:g} seconds per **whole population**, {meta['workers']} concurrent experiment workers.",
        'Each population runs on one CPU worker, with local chains interleaved. All variants retain shaded decoding, 80% guidance on swap moves and cooling from 0.02 to 0.0001.','',
        '| Population | Rotations | Cooperation | Best | Mean | Worst | Mean local moves | Accepted / attempted cooperation |',
        '|---:|---|---|---:|---:|---:|---:|---:|']
    for p in [5,10]:
        for rot in rotation_settings:
            for coop in [False,True]:
                group=[r for r in rows if (r['population'],r['rotations_allowed'],r['cooperate'])==(p,rot,coop)]
                values=[r['objective'] for r in group]
                lines.append(f"| {p} | {rot} | {coop} | {max(values):,} | {statistics.mean(values):,.1f} | {min(values):,} | {statistics.mean(r['local_steps'] for r in group):,.0f} | {sum(r['coop_accepted'] for r in group):,} / {sum(r['coop_attempts'] for r in group):,} |")
    lines+=['','## Paired cooperation effects','','| Population | Rotations | Change in mean | Wins / ties / losses |','|---:|---|---:|---:|']
    for p in [5,10]:
        for rot in rotation_settings:
            a,b=[sorted([r for r in rows if (r['population'],r['rotations_allowed'],r['cooperate'])==(p,rot,coop)],key=lambda r:r['seed']) for coop in [False,True]]
            assert all(x['initial_objectives']==y['initial_objectives'] for x,y in zip(a,b))
            wins=sum(y['objective']>x['objective'] for x,y in zip(a,b));ties=sum(y['objective']==x['objective'] for x,y in zip(a,b))
            change=100*(statistics.mean(r['objective'] for r in b)/statistics.mean(r['objective'] for r in a)-1)
            lines.append(f'| {p} | {rot} | {change:+.2f}% | {wins}/{ties}/{len(a)-wins-ties} |')
    lines+=['',('Rotations relax the packing restrictions; their results are a separate problem variant and must not be treated as improvements on the paper’s fixed-orientation benchmark.' if True in rotation_settings else 'All runs use fixed original orientations; rotation moves are disabled.'),
        '', 'Population 10 divides the same total time among more chains than population 5. Controls distinguish cooperation from merely running multiple starts. All best and final-chain layouts were independently decoded and validated. Current-profit traces are sampled at approximately one-second intervals, not every accepted move.']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seconds',type=float,default=600)
    parser.add_argument('--seeds',type=int,default=10)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--rotation-mode',choices=['both','fixed','allowed'],default='both')
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.seconds<=0 or not math.isfinite(args.seconds) or args.seeds<1 or args.workers<1:parser.error('Invalid budgets')
    run=args.run_dir.resolve();run.mkdir(parents=True,exist_ok=True)
    if (run/'results.json').exists():raise FileExistsError('Results already exist')
    binary=run/'ep_cooperative_solver'
    subprocess.run(['c++','-std=c++17','-O3','-Wall','-Wextra',str(ROOT/'ep_cooperative_sa.cpp'),'-o',str(binary)],check=True)
    instance=load_instance(INSTANCE,m=1,gamma=0);verify_source(instance,INSTANCE.with_suffix('.3kp'));payload=encode(instance)
    rotation_settings={'both':[False,True],'fixed':[False],'allowed':[True]}[args.rotation_mode]
    meta=dict(instance=INSTANCE.name,seeds=args.seeds,seconds_per_population=args.seconds,workers=args.workers,
        population_sizes=[5,10],rotation_settings=rotation_settings,cooperation_probability=.1,cooperation_interval=100,
        swap_guidance_probability=.8,rotation_move_probability=.1,start_temperature=.02,end_temperature=.0001,
        orientation_initialization='original dimensions, also in rotation-enabled runs',
        input_sha256=hashlib.sha256(INSTANCE.read_bytes()).hexdigest(),
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['ep_cooperative_sa.cpp','ep_guided_sa.cpp']})
    configurations=[(p,c,r) for p in [5,10] for r in rotation_settings for c in [False,True]]
    tasks=[]
    for seed in range(1,args.seeds+1):
        # Rotate configuration ordering by two places, keeping coop/control adjacent.
        offset=(2*(seed-1))%len(configurations)
        order=configurations[offset:]+configurations[:offset]
        if seed%2==0:order=list(reversed(order))
        tasks.extend((seed,*config) for config in order)
    rows=[];started=datetime.now(timezone.utc).isoformat()
    def worker(task):
        seed,p,coop,rot=task
        row=json.loads(subprocess.check_output([str(binary),str(args.seconds),str(seed),str(p),str(int(coop)),str(int(rot)),'0','100','0.1'],input=payload,text=True))
        assert (row['population'],row['cooperate'],row['rotations_allowed'])==(p,coop,rot)
        validate_run(instance,row);row.update(seed=seed,variant=label(p,coop,rot))
        return row
    def save(active,state):
        atomic(run/'results.json',dict(metadata=meta,results=sorted(rows,key=lambda r:(r['seed'],r['variant']))))
        atomic(run/'results.status.json',dict(status=state,completed=len(rows),total=len(tasks),workers=args.workers,
            active_runs=[dict(seed=t[0],variant=label(*t[1:])) for t in active],started_utc=started,
            updated_utc=datetime.now(timezone.utc).isoformat()))
    try:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending=iter(tasks);active={}
            for _ in range(min(args.workers,len(tasks))):
                task=next(pending);active[executor.submit(worker,task)]=task
            save(active.values(),'running')
            while active:
                done,_=cf.wait(active,timeout=1,return_when=cf.FIRST_COMPLETED)
                for future in done:
                    active.pop(future);row=future.result();rows.append(row)
                    print(json.dumps({k:v for k,v in row.items() if k not in ['positions','binding','genome','dimensions','inside','history','trace','final_chains']}),flush=True)
                    task=next(pending,None)
                    if task is not None:active[executor.submit(worker,task)]=task
                if done:save(active.values(),'running' if active else 'validating_report')
        (run/'RESULTS.md').write_text(make_report(rows,meta));save([],'complete')
    except BaseException as exc:
        atomic(run/'results.status.json',dict(status='failed',completed=len(rows),total=len(tasks),error=str(exc)));raise


if __name__=='__main__':main()
