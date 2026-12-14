"""Compare exact batched DAG decoding: serial native C, MLX tensor, fused Metal."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import statistics
import time

from benchmark_axis_transfer import atomic
from critical_triple_sa import ranks_of, relation
from direct_graph_sa import decode
from instance_io import load_instance
from mlx_graph import MLXGraphBatch
from native_graph import NativeGraph


class NativeBatch:
    def __init__(self,dims,states):
        self.n=len(dims);self.graphs=[NativeGraph(self.n,dict(enumerate(dims)),s) for s in states]
        self.lib=self.graphs[0].lib
        self.handles=(ctypes.c_void_p*len(states))(*(g.handle for g in self.graphs))
        self.out=(ctypes.c_double*(3*self.n*len(states)))()
        self.valid=(ctypes.c_int*len(states))()
    def run(self):
        self.lib.ng_decode_batch(self.handles,len(self.graphs),self.out,self.valid)
    def lists(self):
        return [[[self.out[(b*self.n+i)*3+a] for a in range(3)] for i in range(self.n)] for b in range(len(self.graphs))],list(self.valid)
    def close(self):
        for g in self.graphs:g.close()


def cases(n,count):
    rng=random.Random(20261118)
    states=[]
    for b in range(count):
        seq=[]
        for _ in range(3):
            order=list(range(n));rng.shuffle(order);seq.append(order)
        ranks=ranks_of(seq)
        edges=[relation(ranks,i,j) for i in range(n) for j in range(i+1,n)]
        # Half are a single-pair trial from a valid sequence-triple initial state.
        if b%2:
            k=rng.randrange(len(edges));u,v,a=edges[k]
            choices=[(s,t,c) for c in range(3) for s,t in ((u,v),(v,u)) if (s,t,c)!=(u,v,a)]
            edges[k]=rng.choice(choices)
        states.append(edges)
    return states


def median_seconds(fn,repeats):
    times=[]
    for _ in range(repeats):
        t=time.perf_counter();fn();times.append(time.perf_counter()-t)
    return statistics.median(times),times


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batches',type=int,nargs='+',default=[1,8,32,128,512])
    p.add_argument('--repeats',type=int,default=15)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if min(args.batches)<1 or args.repeats<1:p.error('Positive batch sizes/repeats required')
    import mlx.core as mx
    root=args.output;root.mkdir(parents=True,exist_ok=False);(root/'source_snapshot').mkdir()
    sources=['mlx_graph.py','native_graph.py','native_graph.c','benchmark_mlx_graph.py','test_mlx_graph.py']
    for name in sources:shutil.copy2(name,root/'source_snapshot'/name)
    path=Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json')
    data=load_instance(path,m=1,gamma=0);ids=sorted(data['items']);dims=[data['items'][i] for i in ids]
    states=cases(len(dims),max(args.batches))
    atomic(root/'cases.json',dict(dimensions=dims,states=states))
    expected=[decode(len(dims),dict(enumerate(dims)),s) for s in states]
    meta=dict(instance=path.stem,n=len(dims),device=mx.device_info(),python=platform.python_version(),
        mlx_version=getattr(mx,'__version__','unknown'),repeats=args.repeats,
        source_hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sources},
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        protocol='Median synchronized batch latency; warm compilation excluded; native baseline is a serial C batch with one ctypes call; half base DAGs, half single-pair proposals.')
    rows=[]
    for batch_size in args.batches:
        batch=states[:batch_size];cpu=NativeBatch(dims,batch);gpu=MLXGraphBatch(dims,batch)
        cpu.run();out,valid=cpu.lists()
        assert [bool(v) for v in valid]==[p is not None for p in expected[:batch_size]]
        for b,ref in enumerate(expected[:batch_size]):
            if ref is not None:assert out[b]==ref
        # Repeat C kernels inside each timer to avoid timer-resolution domination.
        loops=max(1,128//batch_size)
        def cpu_resident():
            for _ in range(loops):cpu.run()
        sec,samples=median_seconds(cpu_resident,args.repeats)
        rows.append(dict(batch=batch_size,backend='native',resident_ms=sec*1000/loops,
                         samples_ms=[s*1000/loops for s in samples],acyclic=sum(valid)))
        for backend in ('tensor','metal'):
            def resident():
                pos,flags=gpu.decode(backend);mx.eval(pos,flags)
                return pos,flags
            resident()  # compile/warm
            pos,flags=resident()
            actual=pos.tolist();valid_gpu=flags.tolist()
            assert valid_gpu==[p is not None for p in expected[:batch_size]]
            for b,ref in enumerate(expected[:batch_size]):
                if ref is not None:assert actual[b]==ref,(batch_size,backend,b)
            sec,samples=median_seconds(resident,args.repeats)
            def host_roundtrip():
                fresh=MLXGraphBatch(dims,batch)
                p,f=fresh.decode(backend)
                return p.tolist(),f.tolist()
            host_sec,host_samples=median_seconds(host_roundtrip,max(3,args.repeats//3))
            row=dict(batch=batch_size,backend=backend,resident_ms=sec*1000,
                     samples_ms=[s*1000 for s in samples],host_roundtrip_ms=host_sec*1000,
                     host_samples_ms=[s*1000 for s in host_samples],acyclic=sum(valid))
            rows.append(row);print(json.dumps({k:v for k,v in row.items() if 'samples' not in k}),flush=True)
            atomic(root/'results.json',dict(metadata=meta,results=rows))
        cpu.close()
    lines=['# MLX graph-kernel options','',f"Device: {meta['device']}. Instance: {meta['instance']}, n={meta['n']}.",
           '', '| Batch | Native C ms | MLX tensor ms | Fused Metal ms | Metal speedup | Metal host roundtrip ms |',
           '|---:|---:|---:|---:|---:|---:|']
    for b in args.batches:
        c,t,m=[next(r for r in rows if r['batch']==b and r['backend']==v) for v in ('native','tensor','metal')]
        lines.append(f"| {b} | {c['resident_ms']:.4f} | {t['resident_ms']:.4f} | {m['resident_ms']:.4f} | {c['resident_ms']/m['resident_ms']:.2f}x | {m['host_roundtrip_ms']:.4f} |")
    lines+=['','Every batch was checked against the Python DAG reference, including feasibility flags and exact coordinates for acyclic graphs. Native C uses a single host call for a serial batch; no per-graph Python loop or list conversion is timed. GPU-resident timings include launch and synchronization, with input tensors already on device. All methods are warmed; medians are reported.', '',
            'Host roundtrip includes dense graph encoding, input creation/evaluation and position/flag readback. It is intentionally separate from device-resident timing. Existing native search retains its graph state, so rebuilding every GPU input from Python is not a competitive integration strategy.', '',
            'These are decode-kernel microbenchmarks, not complete SA throughput or solution-quality results. Dataset: half random valid initial sequence-triple graphs, half single-pair trials. Only native transfer search is the production baseline; the tensor and Metal prototypes do not yet implement GPU-resident proposal selection, acceptance, or chains. GPU timings describe the reported device, not all Apple Silicon hardware.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    atomic(root/'status.json',dict(status='complete',all_cases_validated=True))


if __name__=='__main__':main()
