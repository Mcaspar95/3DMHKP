"""Equal-wall-time benchmark of matched native and GPU-resident transfer populations."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import shutil
import time

from instance_io import load_instance
from transfer_population import initial_population, NativePopulation, MLXPopulation, annealing_schedule
from test_transfer_population import audit_state


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--chains',type=int,default=512)
    p.add_argument('--anneal-transitions',type=int,default=20000,
                   help='Attempted transitions per chain to reach final temperature; then hold it')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--block',type=int,default=8)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--order',nargs='+',choices=['native','mlx'],default=['native','mlx'])
    p.add_argument('--instance',type=Path,default=Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if min(args.seconds,args.chains,args.workers,args.block,args.anneal_transitions)<=0:p.error('Positive budgets required')
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    import mlx.core as mx
    initial=initial_population(load_instance(args.instance,m=1,gamma=0),args.chains,args.seed)
    sources=['transfer_population.py','transfer_population_core.h','native_transfer_population.c',
             'mlx_transfer_population.metal','mlx_parallel_proposal.h','benchmark_transfer_population.py','test_transfer_population.py']
    (root/'source_snapshot').mkdir()
    for name in sources:shutil.copy2(name,root/'source_snapshot'/name)
    metadata=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        device=mx.device_info(),python=platform.python_version(),
        source_hashes={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources},
        instance_sha256=hashlib.sha256(args.instance.read_bytes()).hexdigest(),
        protocol='Sequential runs; same initial chains; shared quantized proposal/acceptance policy; Transition-count geometric cooling .05 to .0001 times total profit, using the same per-chain horizon on both backends, with temperature indexed inside the kernel each transition; hold final temperature after the horizon. Compilation and initialization excluded. Block dispatch, synchronization and periodic summaries included; final readback and independent audits excluded. A final block may overshoot the requested deadline.')
    save(root/'metadata.json',metadata);save(root/'initial.json',initial)
    rows=[];results=[]
    for backend in args.order:
        def factory():
            pop=NativePopulation(initial,args.workers) if backend=='native' else MLXPopulation(initial)
            pop.set_schedule(annealing_schedule(sum(initial['profits']),args.anneal_transitions))
            return pop
        temp0=max(1,round(.05*sum(initial['profits'])*1024))
        warm=factory();warm.advance(args.block,temp0);warm.summary();warm.close();del warm
        pop=factory();history=[];block_times=[]
        def record(elapsed):
            row=dict(backend=backend,seconds=elapsed,**pop.summary());history.append(row)
        record(0)
        start=time.perf_counter();next_report=.5
        while True:
            elapsed=time.perf_counter()-start
            if elapsed>=args.seconds:break
            tick=time.perf_counter();pop.advance(args.block)
            block_times.append(time.perf_counter()-tick)
            elapsed=time.perf_counter()-start
            if elapsed>=next_report:
                record(elapsed);next_report=elapsed+.5
        duration=time.perf_counter()-start
        record(duration)
        snap_start=time.perf_counter();state=pop.snapshot();readback=time.perf_counter()-snap_start
        audit_state(initial,state);pop.close()
        save(root/f'{backend}_state.json',state);save(root/f'{backend}_history.json',history)
        row=dict(backend=backend,seconds=duration,**{k:v for k,v in history[-1].items() if k not in ('backend','seconds')},
            transitions_per_second=history[-1]['steps']/duration,readback_seconds=readback,
            max_block_seconds=max(block_times),mean_block_seconds=sum(block_times)/len(block_times),audited_chains=args.chains)
        results.append(row);rows.extend(history);save(root/'results.json',results)
        print(json.dumps(row),flush=True)
    with (root/'history.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for backend in args.order:
        data=[r for r in rows if r['backend']==backend]
        for col,xkey in enumerate(('seconds','steps')):
            for row,ykey in enumerate(('best','mean_best')):
                axes[row,col].step([r[xkey] for r in data],[r[ykey] for r in data],where='post',label=backend)
                axes[row,col].set_xlabel('Wall time (s)' if col==0 else 'Aggregate attempted transitions')
                axes[row,col].set_ylabel('Best profit across chains' if row==0 else 'Mean per-chain best profit')
                axes[row,col].grid(alpha=.25);axes[row,col].legend()
    fig.suptitle(f'{args.chains} independent transfer chains — {args.instance.stem}\nMatched policy; native {args.workers} workers vs resident MLX; seed {args.seed}')
    fig.savefig(root/'convergence.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
