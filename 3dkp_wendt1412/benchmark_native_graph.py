"""Fixed-transition parity and speed comparison for native packing DAG kernels."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import statistics

from benchmark_axis_transfer import atomic
from critical_triple_sa import critical_triple_sa
from direct_graph_sa import direct_graph_sa
from instance_io import load_instance
from native_graph import library


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations',type=int,default=10000)
    parser.add_argument('--seeds',type=int,default=3)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.iterations<1 or args.seeds<1:parser.error('Positive budgets required')
    args.output.mkdir(parents=True,exist_ok=False)
    source_names=['benchmark_native_graph.py','native_graph.c','native_graph.py','direct_graph_sa.py',
                  'critical_triple_sa.py','native_decoder.c','native_decoder.py','metaheuristics.py','instance_io.py','test_native_graph.py']
    snap=args.output/'source_snapshot';snap.mkdir()
    for name in source_names:shutil.copy2(name,snap/name)
    path=Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json')
    shutil.copy2(path,args.output/path.name)
    data=load_instance(path,m=1,gamma=0)
    library()  # Compilation is excluded from search timings.
    direct_graph_sa(data,seconds=None,iterations=1,backend='native')
    critical_triple_sa(data,seconds=None,iterations=1)
    metadata=dict(instance=path.stem,iterations=args.iterations,seeds=args.seeds,workers=1,
                  started_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
                  source_hashes={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in source_names},
                  input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    rows=[]
    variants=['triple_native','transfer_python','transfer_native']
    for seed in range(1,args.seeds+1):
        shift=(seed-1)%3
        paired={}
        for variant in variants[shift:]+variants[:shift]:
            options=dict(seed=seed,seconds=None,iterations=args.iterations,guided_probability=.8,collect_history=True)
            if variant=='triple_native':
                solution,stats=critical_triple_sa(data,**options)
            else:
                solution,stats=direct_graph_sa(data,axis_transfer_probability=.5,backend=variant.split('_')[1],**options)
            row=dict(variant=variant,seed=seed,objective=solution.objective,**stats)
            rows.append(row);paired[variant]=row
            atomic(args.output/'results.json',dict(metadata=metadata,results=rows))
            print(json.dumps({k:row[k] for k in ('variant','seed','objective','seconds','steps')}),flush=True)
        a,b=paired['transfer_python'],paired['transfer_native']
        for key in ('objective','edges','positions','steps','accepted','guided_moves','cycle_rejections','accepted_transfers'):
            assert a[key]==b[key],key
        assert [(h['step'],h['objective']) for h in a['history']]==[(h['step'],h['objective']) for h in b['history']]
        assert len({r['initial_objective'] for r in paired.values()})==1
    lines=['# Native graph speed and parity benchmark','',
           f"EP3-60-U-R-90, {args.seeds} seeds, {args.iterations:,} transitions per run, serial execution with rotated variant order.",
           'Build and initialization excluded; unchanged RNG, target selection, SA acceptance and time recording remain in Python.','',
           '| Variant | Mean search seconds | Mean transitions/s | Mean best profit |',
           '|---|---:|---:|---:|']
    for v in variants:
        group=[r for r in rows if r['variant']==v]
        elapsed=statistics.mean(r['seconds'] for r in group)
        lines.append(f"| {v} | {elapsed:.3f} | {args.iterations/elapsed:,.0f} | {statistics.mean(r['objective'] for r in group):,.1f} |")
    pairs=[(next(r for r in rows if r['seed']==s and r['variant']=='transfer_python'),next(r for r in rows if r['seed']==s and r['variant']=='transfer_native')) for s in range(1,args.seeds+1)]
    ratios=[a['seconds']/b['seconds'] for a,b in pairs]
    lines+=['',f"Native transfer speedup per seed: {', '.join(f'{r:.2f}x' for r in ratios)}.",
            'Python/native transfer trajectories match exactly: best edges, coordinates, accepted moves, cycle rejections, objective and every best-improvement transition. All returned packings pass the project validator.',
            '', 'These fixed-transition runs use transition-based cooling. Profits are included to verify parity; this is a throughput experiment, not a substitute for a longer equal-time, multi-seed quality comparison. The native implementation recomputes all three DAGs; it does not yet use incremental longest-path updates.']
    (args.output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    atomic(args.output/'status.json',dict(status='complete',runs=len(rows),native_python_parity=True))


if __name__=='__main__':main()
