"""Identical-transition experiment for launch size and CPU/GPU synchronization."""
import hashlib,json,random,statistics,time,shutil
from pathlib import Path
from instance_io import load_instance
from transfer_population import NativePopulation,MLXPopulation,initial_population,annealing_schedule
from test_transfer_population import audit_state


def main():
    import mlx.core as mx
    root=Path('experiments/transfer_blocks_20261118');root.mkdir(exist_ok=False)
    initial=initial_population(load_instance(Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'),m=1,gamma=0),512,1)
    steps=512;schedule=annealing_schedule(sum(initial['profits']),400) # exercise final-temperature hold too
    configs=[('native',8,1,0),('mlx',8,1,0),('mlx',32,1,0),('mlx',128,1,0),('mlx',512,1,0),('mlx',8,16,0),('mlx',8,1,.5)]
    def create(backend):
        p=NativePopulation(initial,4) if backend=='native' else MLXPopulation(initial)
        p.set_schedule(schedule);return p
    sources=['transfer_population.py','native_transfer_population.c','transfer_population_core.h','mlx_transfer_population.metal','mlx_parallel_proposal.h','benchmark_transfer_blocks.py']
    (root/'source_snapshot').mkdir()
    for s in sources:shutil.copy2(s,root/'source_snapshot'/s)
    (root/'metadata.json').write_text(json.dumps(dict(device=mx.device_info(),steps_per_chain=steps,chains=512,anneal_horizon=400,repeats=3,seed=1,source_hashes={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources},protocol='Randomized variant order per repeat, identical initial states and per-transition temperatures. Warm compilation/initialization, final snapshot and audit excluded; final synchronization included. No periodic summaries except labeled .5s variant.'),indent=2))
    reference=create('native');reference.advance(steps,1);expected=reference.snapshot();audit_state(initial,expected);reference.close()
    digest=lambda s:hashlib.sha256(json.dumps(s,separators=(',',':')).encode()).hexdigest()
    expected_hash=digest(expected);del expected
    for backend,block,queue,interval in configs:
        warm=create(backend);warm.advance(block,1);warm.close()
    rows=[]
    for repeat in range(3):
        order=configs.copy();random.Random(123+repeat).shuffle(order)
        for backend,block,queue,interval in order:
            p=create(backend);start=time.perf_counter();last_report=start;syncs=0;reports=0
            for k in range(steps//block):
                if backend=='mlx':
                    p.advance(block,1,synchronize=queue==1)
                    if queue==1:syncs+=1
                    elif (k+1)%queue==0:p.synchronize();syncs+=1
                else:p.advance(block,1)
                if interval and time.perf_counter()-last_report>=interval:
                    p.summary();reports+=1;last_report=time.perf_counter()
            if backend=='mlx':p.synchronize()
            elapsed=time.perf_counter()-start
            state=p.snapshot();assert digest(state)==expected_hash,(backend,block,queue,repeat)
            summary=p.summary();p.close()
            row=dict(backend=backend,block=block,queue=queue,summary_interval=interval,repeat=repeat,seconds=elapsed,transitions_per_second=steps*512/elapsed,launches=steps//block,waits=syncs,summary_reads=reports,state_hash=expected_hash,**summary)
            rows.append(row);(root/'samples.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    results=[]
    for backend,block,queue,interval in configs:
        samples=[r['transitions_per_second'] for r in rows if (r['backend'],r['block'],r['queue'],r['summary_interval'])==(backend,block,queue,interval)]
        results.append(dict(backend=backend,block=block,queue=queue,summary_interval=interval,median_tps=statistics.median(samples),min_tps=min(samples),max_tps=max(samples)))
    (root/'results.json').write_text(json.dumps(results,indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=[f"{r['backend']} / {r['block']} steps"+(f" / queue {r['queue']}" if r['queue']>1 else '')+(' / summaries' if r['summary_interval'] else '') for r in results]
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained');ax.barh(labels,[r['median_tps'] for r in results]);ax.invert_yaxis();ax.set_xlabel('Aggregate transitions / second (median of 3)');ax.set_title('512 chains × 512 transitions — identical final states in every run');fig.savefig(root/'throughput.png',dpi=160)

if __name__=='__main__':main()
