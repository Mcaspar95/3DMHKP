"""Sequence triple vs native transfers: paired timed runs, histories and plots."""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics

from audit_axis_transfer import audit
from benchmark_axis_transfer import atomic
from critical_triple_sa import critical_triple_sa
from direct_graph_sa import direct_graph_sa
from instance_io import load_instance
from native_graph import library

VARIANTS = ('triple80', 'transfer80')
LABELS = {'triple80': 'Sequence triple', 'transfer80': 'Native transfers'}
COLORS = {'triple80': '#2563eb', 'transfer80': '#db6600'}
SOURCES = ['benchmark_native_pair.py','audit_axis_transfer.py','benchmark_axis_transfer.py',
    'critical_triple_sa.py','direct_graph_sa.py','native_graph.py','native_graph.c',
    'instance_io.py','metaheuristics.py','native_decoder.py','native_decoder.c']


def worker(variant, seed, input_path, output, seconds):
    from metaheuristics import _NATIVE_BACKEND
    if _NATIVE_BACKEND is None:
        raise RuntimeError('The sequence-triple native decoder is unavailable')
    root = Path(output) / f'seed-{seed}'
    root.mkdir(exist_ok=True)
    data = load_instance(Path(input_path), m=1, gamma=0)
    with (root/f'{variant}.history.jsonl').open('w') as stream:
        def progress(event):
            stream.write(json.dumps(event)+'\n');stream.flush()
            atomic(root/f'{variant}.progress.json',dict(status='running',last_improvement=event))
        options = dict(seed=seed,seconds=seconds,guided_probability=.8,
                       collect_history=True,progress_callback=progress)
        if variant == 'triple80':
            solution, stats = critical_triple_sa(data,**options)
            stats['backend']='native'
        else:
            solution, stats = direct_graph_sa(data,backend='native',axis_transfer_probability=.5,**options)
    row=dict(instance=Path(input_path).stem,seed=seed,variant=variant,objective=solution.objective,
        served=len(solution.served),packing=[dict(customer=p.customer,position=p.position,dimensions=p.dims)
                                           for p in solution.packing[1]],**stats)
    atomic(root/f'{variant}.json',row)
    atomic(root/f'{variant}.progress.json',dict(status='complete',objective=row['objective'],steps=row['steps'],
        seconds=row['seconds'],last_improvement=row['history'][-1]))
    return row


def validate_histories(root, rows):
    for row in rows:
        h=row['history']
        assert row['backend']=='native'
        assert h[0]['step']==0 and h[0]['objective']==row['initial_objective']
        assert h[-1]['objective']==row['objective']
        assert h[-1]['step']<=row['steps'] and h[-1]['seconds']<=row['seconds']
        for a,b in zip(h,h[1:]):
            assert a['step']<b['step'] and a['objective']<b['objective'] and a['seconds']<=b['seconds']
        log=[json.loads(line) for line in (root/f"seed-{row['seed']}"/f"{row['variant']}.history.jsonl").read_text().splitlines()]
        assert h==log


def at(row, key, values):
    h=row['history']
    xs=[0]+[e[key] for e in h[1:]]
    return [h[bisect_right(xs,x)-1]['objective'] for x in values]


def plot(root,rows,meta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    def style(ax,key,title):
        ax.set(title=title,xlabel='Attempted transitions' if key=='step' else 'Elapsed search time (seconds)',
               ylabel='Best feasible profit',xlim=(0,None))
        ax.grid(alpha=.2)
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    fig,axes=plt.subplots(1,2,figsize=(13,5.3))
    common_steps=min(r['steps'] for r in rows)
    for ax,key,limit in zip(axes,('step','seconds'),(common_steps,meta['seconds'])):
        grid=sorted({0,limit}|{h[key] for r in rows for h in r['history'] if h[key]<=limit})
        for v in VARIANTS:
            curves=[at(r,key,grid) for r in rows if r['variant']==v]
            mean=[statistics.mean(ys) for ys in zip(*curves)]
            low=[min(ys) for ys in zip(*curves)];high=[max(ys) for ys in zip(*curves)]
            ax.step(grid,mean,where='post',color=COLORS[v],lw=2,label=LABELS[v])
            ax.fill_between(grid,low,high,step='post',color=COLORS[v],alpha=.12)
        style(ax,key,'Mean progress over transitions' if key=='step' else 'Mean progress over wall time')
        ax.legend(loc='lower right')
    fig.suptitle(f"{meta['instance']} | {meta['seconds']:g}s per run | {meta['seeds']} paired seeds",fontsize=14)
    fig.text(.5,.035,'Shading: seed minimum–maximum. Transition panel stops at the common observed count; no extrapolation.',ha='center',fontsize=9)
    fig.text(.5,.005,'Both decoders native. Cooling follows elapsed time; equal transition counts do not imply equal temperatures.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.93))
    fig.savefig(root/'convergence.png',dpi=180);fig.savefig(root/'convergence.svg');plt.close(fig)
    fig,axes=plt.subplots(meta['seeds'],2,figsize=(13,3.7*meta['seeds']),squeeze=False)
    for seed,pair in zip(meta['seed_values'],axes):
        for ax,key in zip(pair,('step','seconds')):
            for v in VARIANTS:
                r=next(r for r in rows if r['seed']==seed and r['variant']==v)
                end=r['steps'] if key=='step' else r['seconds']
                x=[0]+[h[key] for h in r['history'][1:]]+[end]
                y=[h['objective'] for h in r['history']]+[r['objective']]
                ax.step(x,y,where='post',color=COLORS[v],label=LABELS[v])
                ax.scatter([end],[r['objective']],color=COLORS[v],s=20)
            style(ax,key,f'Seed {seed}: '+('transitions' if key=='step' else 'wall time'))
            ax.legend(loc='lower right',fontsize=8)
    fig.suptitle('Individual paired runs — full observed trajectories',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(root/'per_seed.png',dpi=170);fig.savefig(root/'per_seed.svg');plt.close(fig)
    return common_steps


def report(root,rows,meta,common_steps):
    lines=['# Sequence triple versus native transfers','',
           f"{meta['instance']}; {meta['seconds']:g} seconds per run; seeds {meta['seed_values']}; {meta['workers']} concurrent processes.",
           'Both implementations use native graph decoding and identical initial packings per seed.','',
           '| Seed | Initial | Triple profit | Transfer profit | Difference | Triple transitions | Transfer transitions |',
           '|---|---:|---:|---:|---:|---:|---:|']
    diffs=[]
    for seed in meta['seed_values']:
        a,b=[next(r for r in rows if r['seed']==seed and r['variant']==v) for v in VARIANTS]
        assert a['initial_objective']==b['initial_objective']
        diff=b['objective']-a['objective'];diffs.append(diff)
        lines.append(f"| {seed} | {a['initial_objective']:,.0f} | {a['objective']:,.0f} | {b['objective']:,.0f} | {diff:+,.0f} | {a['steps']:,} | {b['steps']:,} |")
    groups={v:[r for r in rows if r['variant']==v] for v in VARIANTS}
    lines+=['','| Method | Mean profit | Best profit | Mean transitions |','|---|---:|---:|---:|']
    for v,g in groups.items():
        lines.append(f"| {LABELS[v]} | {statistics.mean(r['objective'] for r in g):,.1f} | {max(r['objective'] for r in g):,.0f} | {statistics.mean(r['steps'] for r in g):,.0f} |")
    lines+=['',f"Native transfers win/tie/lose: {sum(d>0 for d in diffs)}/{sum(d==0 for d in diffs)}/{sum(d<0 for d in diffs)}. Mean paired profit difference: {statistics.mean(diffs):+,.1f}.",
            '', '![Mean convergence](convergence.png)', '', '![Per-seed convergence](per_seed.png)', '',
            '## Protocol and interpretation','',
            'Only sequence triple and transfers are benchmarked; no reversal-only variant or MLX experiment is run. Both use 80% critical-path-guided pair selection. Transfers choose same-axis reversal or an other-axis change with equal probability. Axis changes choose uniformly among four other-axis directions, with cycle checks. Fixed orientations, no restarts or retuning. Geometric cooling: 0.05 to 0.0001 times total item profit.', '',
            'Attempted transitions include rejected moves. Curves show every strict best-profit improvement. The mean transition panel uses only the common observed transition range across all runs; individual panels retain full trajectories. Shading is the seed min/max, not a confidence interval. Cooling is time-based, so equal transition counts do not imply equal temperatures.', '',
            f"All {len(rows)} runs have independent 300-second wall-time budgets (or the configured smoke-test budget) and share CPU resources: {meta['workers']} processes on {meta['logical_cpus']} reported logical CPUs. Timings include search/history logging but exclude initialization and compilation. This is a small paired-seed comparison, not a statistical superiority claim. All returned solutions and histories are audited; sources and inputs are snapshotted and hashed. Common plot range: {common_steps:,} transitions."]
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,default=300)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--instance',type=Path,default=Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.seeds<1 or args.workers<1 or not math.isfinite(args.seconds) or args.seconds<=0:p.error('Positive budgets required')
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False);(root/'source_snapshot').mkdir()
    for name in SOURCES:shutil.copy2(name,root/'source_snapshot'/name)
    shutil.copy2(args.instance,root/args.instance.name)
    library()
    workers=min(args.workers,2*args.seeds)
    meta=dict(instance=args.instance.stem,seconds=args.seconds,seeds=args.seeds,seed_values=list(range(1,args.seeds+1)),
              variants=list(VARIANTS),workers=workers,logical_cpus=os.cpu_count(),python=platform.python_version(),
              started_utc=datetime.now(timezone.utc).isoformat(),native_required=True,
              source_hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in SOURCES},
              input_hashes={args.instance.stem:hashlib.sha256(args.instance.read_bytes()).hexdigest()})
    rows=[];atomic(root/'results.json',dict(metadata=meta,results=rows))
    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            tasks=[(seed,v) for seed in meta['seed_values'] for v in (VARIANTS if seed%2 else VARIANTS[::-1])]
            active={executor.submit(worker,v,seed,str(root/args.instance.name),str(root),args.seconds):(seed,v) for seed,v in tasks}
            while active:
                done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future);r=future.result();rows.append(r)
                    atomic(root/'results.json',dict(metadata=meta,results=rows))
                    print(json.dumps({k:r[k] for k in ('seed','variant','objective','steps')}),flush=True)
                atomic(root/'status.json',dict(status='running',completed=len(rows),total=2*args.seeds,
                       active=[dict(seed=s,variant=v) for s,v in active.values()],updated_utc=datetime.now(timezone.utc).isoformat()))
        rows.sort(key=lambda r:(r['seed'],VARIANTS.index(r['variant'])))
        atomic(root/'results.json',dict(metadata=meta,results=rows))
        audit(root);validate_histories(root,rows)
        with (root/'improvements.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['seed','variant','transition','elapsed_seconds','best_profit'])
            for r in rows:
                for h in r['history']:w.writerow([r['seed'],r['variant'],h['step'],h['seconds'],h['objective']])
        common=plot(root,rows,meta);report(root,rows,meta,common)
        atomic(root/'status.json',dict(status='complete',completed=len(rows),histories_validated=True,finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as exc:
        atomic(root/'status.json',dict(status='failed',completed=len(rows),error=repr(exc)))
        raise


if __name__=='__main__':main()
