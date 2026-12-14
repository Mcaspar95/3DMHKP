"""Controlled cumulative ablation of cooperative GPU selection and traversal."""
import hashlib,json,random,statistics,time,shutil
from pathlib import Path
from instance_io import load_instance
from transfer_population import NativePopulation,MLXPopulation,initial_population,annealing_schedule
from test_transfer_population import audit_state

LABELS=['serial GPU','parallel selection','+ profit/convergence','+ dense traversal','+ bitset traversal']

def main():
    import mlx.core as mx
    root=Path('experiments/mlx_parallel_20261118');root.mkdir(exist_ok=False)
    initial=initial_population(load_instance(Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'),m=1,gamma=0),512,1)
    steps=512;block=8;schedule=annealing_schedule(sum(initial['profits']),400)
    def create(stage):
        p=NativePopulation(initial,4) if stage==-1 else MLXPopulation(initial,stage)
        p.set_schedule(schedule);return p
    sources=['transfer_population.py','native_transfer_population.c','transfer_population_core.h','mlx_transfer_population.metal','mlx_parallel_proposal.h','benchmark_mlx_parallel.py','test_mlx_parallel.py']
    (root/'source_snapshot').mkdir()
    for s in sources:shutil.copy2(s,root/'source_snapshot'/s)
    (root/'metadata.json').write_text(json.dumps(dict(device=mx.device_info(),steps_per_chain=steps,chains=512,block=block,anneal_horizon=400,repeats=3,seed=1,source_hashes={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources},protocol='Cumulative stages; randomized order per repeat; synchronized every block. Same initial population and per-transition temperatures. Compilation, initial upload, final readback/audit excluded; no summaries in timed region.'),indent=2))
    digest=lambda s:hashlib.sha256(json.dumps(s,separators=(',',':')).encode()).hexdigest()
    ref=create(-1);ref.advance(steps);state=ref.snapshot();audit_state(initial,state);expected=digest(state);ref.close();del state
    for stage in range(-1,5):
        warm=create(stage);warm.advance(block);warm.close()
    rows=[]
    for repeat in range(3):
        order=list(range(-1,5));random.Random(281+repeat).shuffle(order)
        for stage in order:
            p=create(stage);start=time.perf_counter()
            for _ in range(steps//block):p.advance(block)
            elapsed=time.perf_counter()-start
            assert digest(p.snapshot())==expected,(stage,repeat)
            row=dict(stage=stage,label='native CPU' if stage==-1 else LABELS[stage],repeat=repeat,seconds=elapsed,transitions_per_second=steps*512/elapsed,state_hash=expected,**p.summary());p.close()
            rows.append(row);(root/'samples.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    results=[]
    for stage in range(-1,5):
        samples=[r['transitions_per_second'] for r in rows if r['stage']==stage]
        results.append(dict(stage=stage,label='native CPU' if stage==-1 else LABELS[stage],median_tps=statistics.median(samples),min_tps=min(samples),max_tps=max(samples)))
    (root/'results.json').write_text(json.dumps(results,indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained');ax.barh([r['label'] for r in results],[r['median_tps'] for r in results]);ax.invert_yaxis();ax.set_xlabel('Aggregate transitions / second (median of 3)');ax.set_title('512 chains × 512 transitions — exact native/GPU state parity');fig.savefig(root/'throughput.png',dpi=160)

if __name__=='__main__':main()
