"""Long resource-matched comparison: native transfers versus fully native guided triples."""
import argparse
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import platform
import shutil
import time
import traceback

from instance_io import load_instance
from transfer_population import initial_population,NativePopulation,annealing_schedule
from triple_population import NativeTriplePopulation
from critical_triple_sa import relation,ranks_of
from direct_graph_sa import decode
from test_transfer_population import audit_state


def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def checkpoint(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with gzip.open(tmp,'wb',compresslevel=1) as f:pickle.dump(value,f,protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def audit_triples(initial,state):
    n=initial['n'];dims=dict(enumerate(initial['dims']));profits=initial['profits'];cap=initial['cap']
    assert len(state)==initial['chains']
    for b,s in enumerate(state):
        assert s['best']>=s['score'] and s['best']>=initial['meta'][b][2]
        for gkey,pkey,scorekey in [('genome','pos','score'),('best_genome','best_pos','best')]:
            g=s[gkey];assert all(sorted(seq)==list(range(n)) for seq in g[:3]);assert list(g[3])==[0]*n
            r=ranks_of(g);edges=[relation(r,i,j) for i in range(n) for j in range(i+1,n)]
            expected=decode(n,dims,edges)
            actual=[list(s[pkey][i]) for i in range(n)]
            assert expected==actual,(b,gkey)
            score=sum(profits[i] for i in range(n) if all(actual[i][a]+dims[i][a]<=cap[a] for a in range(3)))
            assert score==s[scorekey]


def best_packing(initial,method,state):
    if method=='transfer':
        b=max(range(initial['chains']),key=lambda i:state['meta'][i][2]);pos=state['best_pos'][b];score=state['meta'][b][2]
    else:
        b=max(range(initial['chains']),key=lambda i:state[i]['best']);pos=state[b]['best_pos'];score=state[b]['best']
    items=[dict(customer=initial['ids'][i],position=list(pos[i]),dimensions=initial['dims'][i],profit=initial['profits'][i]) for i in range(initial['n']) if all(pos[i][a]+initial['dims'][i][a]<=initial['cap'][a] for a in range(3))]
    assert sum(x['profit'] for x in items)==score
    return dict(chain=b,chain_seed=initial['chain_seeds'][b],profit=score,container=initial['cap'],packing=items)


def report(root,metadata,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for result in results:
        name=result['method'];history=json.loads((root/f'{name}_history.json').read_text())
        for row,key in enumerate(('best','mean_best')):
            for col,xkey in enumerate(('seconds','steps')):
                axes[row,col].step([h[xkey]/3600 if col==0 else h[xkey] for h in history],[h[key] for h in history],where='post',label=name)
                axes[row,col].set_xlabel('Search wall time (hours)' if col==0 else 'Aggregate attempted transitions')
                axes[row,col].set_ylabel('Best profit' if row==0 else 'Mean per-chain best profit')
                axes[row,col].grid(alpha=.2);axes[row,col].legend()
    fig.suptitle(f"{metadata['instance']} — {metadata['chains']} independent chains, {metadata['workers']} workers per method\nPer-method calibrated transition cooling; temperatures differ at equal transition counts")
    fig.savefig(root/'convergence.png',dpi=160);plt.close(fig)
    lines=['# Long CPU population comparison','',f"{metadata['instance']}; {metadata['seconds_per_method']/3600:g} hours per method; {metadata['chains']} matched initial chains; four-worker implementations run sequentially.",'','| Method | Best profit | Mean best | Transitions | Transitions/s | Annealing transitions/chain |','|---|---:|---:|---:|---:|---:|']
    for r in results:lines.append(f"| {r['method']} | {r['best']:,} | {r['mean_best']:,.1f} | {r['steps']:,} | {r['steps']/r['seconds']:,.0f} | {r['anneal_horizon']:,} |")
    lines+=['','Both methods run entirely native C proposal, decoding and acceptance loops, each with four worker threads and no Python per-transition calls. Transfers retain xorshift32 and quantized acceptance; triples reproduce the earlier MT19937 sampling and floating-point Metropolis rules in C. The triple port is checked against complete Python reference trajectories. Both use 80% guidance, fixed orientations and no restarts or cooperation. The triple variant is our Egeblad representation experiment, not a reproduction of the full published algorithm.','','Cooling is indexed by attempted transitions per chain. Each method has a fixed horizon calibrated before its timed run to approximately fill its wall-time budget. Both cool geometrically from 0.05 to 0.0001 times total profit. Final temperature is held if the horizon is reached early; if execution slows, the endpoint may not be reached. Different horizons mean equal transition counts do not imply equal temperatures. Calibration does not tune solution quality; calibration states are discarded.','','All final current and best packings are independently audited. Search wall-time includes regular histories and periodic checkpoint overhead. Initialization, compilation, calibration, final checkpoint/readback and final audit are excluded. Final block overshoot is reported. One instance and one 512-chain population per method; this is not a multi-instance superiority claim.','','![Convergence](convergence.png)']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,default=10800)
    p.add_argument('--calibration-seconds',type=float,default=45)
    p.add_argument('--chains',type=int,default=512)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--block',type=int,default=8)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--checkpoint-seconds',type=float,default=300)
    p.add_argument('--report-seconds',type=float,default=10)
    p.add_argument('--instance',type=Path,default=Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if any(not math.isfinite(v) or v<=0 for v in (args.seconds,args.calibration_seconds,args.chains,args.workers,args.block,args.checkpoint_seconds,args.report_seconds)):p.error('Positive finite budgets required')
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    data=load_instance(args.instance,m=1,gamma=0)
    initial=initial_population(data,args.chains,args.seed)
    sources=[x for x in Path(__file__).parent.iterdir() if x.is_file() and x.suffix in ('.py','.c','.h','.metal')]
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for source in sources:shutil.copy2(source,snapshot/source.name)
    shutil.copy2(args.instance,root/args.instance.name)
    checkpoint(root/'initial.pkl.gz',initial)
    meta=dict(instance=args.instance.stem,seconds_per_method=args.seconds,chains=args.chains,workers=args.workers,seed=args.seed,block=args.block,logical_cpus=os.cpu_count(),python=platform.python_version(),started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),order=['transfer','triple'],implementation='Both complete native C loops, four thread workers each',calibration_seconds=args.calibration_seconds,cooling='Per-method calibrated fixed transition-count horizon',source_hashes={s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},input_sha256=hashlib.sha256(args.instance.read_bytes()).hexdigest())
    atomic(root/'metadata.json',meta)
    results=[];calibrations={}
    def status(phase,**values):
        atomic(root/'status.json',dict(status=phase,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),completed_methods=[r['method'] for r in results],**values))
    def factory(method):return NativePopulation(initial,args.workers) if method=='transfer' else NativeTriplePopulation(data,initial,args.workers)
    try:
        # Calibrate at several temperatures so the horizon is not inferred only
        # from random initial graphs or only from the high-temperature regime.
        for method in meta['order']:
            status('calibrating',method=method)
            pop=factory(method);start=time.perf_counter();samples=[]
            try:
                for fraction in (0,.5,1):
                    temp=max(1,round(sum(initial['profits'])*.05*.002**fraction*1024))
                    pop.set_schedule([temp]);tick=time.perf_counter();before=pop.summary()['steps']
                    while time.perf_counter()-tick<args.calibration_seconds/3:pop.advance(args.block)
                    elapsed=time.perf_counter()-tick;steps=pop.summary()['steps']-before
                    samples.append(dict(fraction=fraction,seconds=elapsed,steps=steps,tps=steps/elapsed))
                elapsed=time.perf_counter()-start;steps=pop.summary()['steps']
                # Equal-duration phases make the pooled rate an arithmetic mean.
                rate=steps/elapsed;horizon=max(1,round(rate*args.seconds/args.chains))
                if horizon>=2**32:raise ValueError('Calibration exceeds uint32 per-chain counter range')
                calibrations[method]=dict(tps=rate,horizon=horizon,samples=samples)
                atomic(root/'calibration.json',calibrations)
                print(json.dumps(dict(event='calibrated',method=method,**calibrations[method])),flush=True)
            finally:pop.close()
        for method in meta['order']:
            status('initializing',method=method)
            pop=factory(method);horizon=calibrations[method]['horizon']
            pop.set_schedule(annealing_schedule(sum(initial['profits']),horizon))
            history=[]
            def record(elapsed):
                row=dict(method=method,seconds=elapsed,**pop.summary())
                row['steps_per_chain']=row['steps']//args.chains
                row['cooling_fraction']=min(1,row['steps_per_chain']/horizon)
                history.append(row)
                atomic(root/f'{method}_history.json',history)
                status('running',method=method,budget_seconds=args.seconds,anneal_horizon=horizon,**{k:v for k,v in row.items() if k!='method'})
                return row
            record(0);start=time.perf_counter();next_report=args.report_seconds;next_checkpoint=args.checkpoint_seconds
            try:
                with (root/f'{method}_history.csv').open('w') as f:
                    writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerow(history[0]);f.flush()
                    while time.perf_counter()-start<args.seconds:
                        pop.advance(args.block);elapsed=time.perf_counter()-start
                        if elapsed>=next_report:
                            row=record(elapsed);writer.writerow(row);f.flush();next_report=elapsed+args.report_seconds
                        if elapsed>=next_checkpoint:
                            state=pop.snapshot()
                            checkpoint(root/f'{method}_checkpoint.pkl.gz',dict(method=method,elapsed_seconds=elapsed,anneal_horizon=horizon,state=state,initial=initial))
                            next_checkpoint=time.perf_counter()-start+args.checkpoint_seconds
                    elapsed=time.perf_counter()-start;row=record(elapsed);writer.writerow(row);f.flush()
                status('auditing',method=method,**{k:v for k,v in row.items() if k!='method'})
                state=pop.snapshot()
                checkpoint(root/f'{method}_checkpoint.pkl.gz',dict(method=method,elapsed_seconds=elapsed,anneal_horizon=horizon,state=state,initial=initial))
                if method=='transfer':audit_state(initial,state)
                else:audit_triples(initial,state)
                atomic(root/f'{method}_best_packing.json',best_packing(initial,method,state))
                result=dict(**row,anneal_horizon=horizon,audited=True,overshoot_seconds=max(0,elapsed-args.seconds))
                results.append(result);atomic(root/'results.json',results)
                report(root,meta,results)
                print(json.dumps(dict(event='completed',**result)),flush=True)
            finally:pop.close()
        status('complete',results=results)
    except BaseException as e:
        status('failed',error=repr(e),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
