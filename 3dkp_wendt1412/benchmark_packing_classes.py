"""Paired Egeblad oracle queries and end-to-end exact Benders pilot."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import ortools
from exact_benders import packing_oracle, exact_benders, _validate
from instance_io import load_instance
from packing_class_oracle import packing_class_oracle, validate_witness

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--oracle-seconds',type=float,default=3)
    parser.add_argument('--exact-seconds',type=float,default=20)
    parser.add_argument('--class-backend',choices=('lazy','direct'),default='lazy')
    parser.add_argument('--queries-from',type=Path)
    parser.add_argument('--small-suite',action='store_true',help='All twenty 20-box instances, including full optimization')
    parser.add_argument('--suite-size',type=int,choices=(20,40,60),help='All twenty instances of this size, including full optimization')
    parser.add_argument('--rotations',action='store_true')
    parser.add_argument('--parallel-instances',type=int,choices=(1,4),default=1)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/packing_classes_20261123')
    args = parser.parse_args()
    if args.small_suite and args.suite_size not in (None,20):
        parser.error('--small-suite cannot be combined with a different --suite-size')
    suite_size=args.suite_size or (20 if args.small_suite else None)
    if args.rotations and args.class_backend != 'direct':
        parser.error('Rotations require the direct class backend')
    if args.parallel_instances == 4 and (args.class_backend != 'direct' or not suite_size):
        parser.error('Four-instance scheduling requires a full suite and the direct backend')
    class_method = 'packing_class' if args.class_backend == 'lazy' else 'packing_class_direct'
    class_oracle = packing_class_oracle
    if args.class_backend == 'direct':
        from direct_packing_class import direct_packing_class_oracle, library
        library()  # Compile once outside measured query / exact-search budgets.
        class_oracle = direct_packing_class_oracle
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    snapshot=out/'source_snapshot'; snapshot.mkdir()
    hashes={}
    for name in ('packing_class_oracle.py','direct_packing_class.py','native_packing_class.cpp','test_direct_packing_class.py','exact_benders.py','benchmark_packing_classes.py','test_packing_class_oracle.py','instance_io.py','routing_bounds.py','metaheuristics.py'):
        data=(ROOT/name).read_bytes();(snapshot/name).write_bytes(data)
        hashes[name]=hashlib.sha256(data).hexdigest()
    queries=[];instances={}
    # Stratify across all three sizes and all five geometry families. The R-90
    # variant is fixed in advance. No BKS or known outcome selects query sets.
    names=([p.stem for p in sorted((ROOT/'instances/Pisinger_Egeblad_09').glob(f'ep3-{suite_size}-*.json')) if not p.name.endswith('.bks.json')]
           if suite_size else [f'ep3-{n}-{family}-R-90' for n in (20,40,60) for family in ('C','D','F','L','U')])
    if suite_size:assert len(names)==20
    for name in names:
            path=ROOT/'instances/Pisinger_Egeblad_09'/f'{name}.json'
            ins=instances[name]=load_instance(path,gamma=0)
            data=path.read_bytes();(snapshot/path.name).write_bytes(data)
            hashes[path.name]=hashlib.sha256(data).hexdigest()
            C=ins['vehicles'][1]
            eligible=[i for i,d in ins['items'].items() if all(x<=y for x,y in zip(sorted(d),sorted(C)))] if args.rotations else [i for i,d in ins['items'].items() if all(d[a]<=C[a] for a in range(3))]
            order=sorted(eligible,key=lambda i:(-ins['revenues'][i]/math.prod(ins['items'][i]),i))
            for fraction in (.65,.95):
                ids=[];volume=0
                for i in order:
                    v=math.prod(ins['items'][i])
                    if volume+v <= fraction*math.prod(C):
                        ids.append(i);volume+=v
                queries.append(dict(instance=name,target_fill=fraction,ids=sorted(ids),
                                    actual_fill=volume/math.prod(C)))
    if args.queries_from:
        frozen=json.loads(args.queries_from.read_text())['queries']
        assert queries == frozen, 'Generated queries differ from frozen workload'
        queries=frozen
    protocol={'workers':1,'seed':0,'allow_rotations':args.rotations,'small_suite':args.small_suite,'suite_size':suite_size,'class_backend':args.class_backend,
              'concurrent_optimization_instances':args.parallel_instances,
              'oracle_seconds':args.oracle_seconds,'exact_seconds':args.exact_seconds,
              'queries':queries,'source_sha256':hashes,'ortools':ortools.__version__,
              'python':platform.python_version(),
              'scope':('CP-SAT Boolean packing-class master with lazy interval/capacity cuts.' if args.class_backend=='lazy' else
                       'Native partial-graph DFS, direct comparability decomposition, C4/P3/clique propagation, twin symmetry; no conservative-scale node strengthening; greedy sufficient Avoid_cliques.'),
              'budgets':'Class budget includes construction/checks; legacy separation solver limit excludes model construction; all elapsed times reported.',
              'exact_master':'Existing exact_benders unchanged master/bounds, only packing oracle switched; not GUI Full bound stack.'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    results=[];exact=[]
    def save():
        (out/'results.json').write_text(json.dumps({'oracle':results,'exact':exact},indent=2))
    for qindex,q in enumerate(queries):
        ins=instances[q['instance']];C=ins['vehicles'][1]
        methods=['separation',class_method] if qindex%2==0 else [class_method,'separation']
        verdicts=[]
        for method in methods:
            stats={};t=time.monotonic()
            kwargs=dict(time_limit=args.oracle_seconds,workers=1,seed=0,allow_rotations=args.rotations)
            if method==class_method:
                status,boxes=class_oracle(ins,q['ids'],C,stats=stats,**kwargs)
            else:
                status,boxes=packing_oracle(ins,q['ids'],C,**kwargs)
            elapsed=time.monotonic()-t
            if status=='FEASIBLE':validate_witness(ins,q['ids'],C,boxes,allow_rotations=args.rotations)
            verdicts.append(status)
            row=dict(query=qindex,**q,method=method,status=status,seconds=elapsed,stats=stats,
                     witness=None if boxes is None else [asdict(p) for p in boxes])
            results.append(row);save()
            print(json.dumps({k:v for k,v in row.items() if k not in ('witness','stats','ids')}),flush=True)
        assert not ('FEASIBLE' in verdicts and 'INFEASIBLE' in verdicts), q
    if args.parallel_instances == 4:
        subprocess.run([sys.executable,str(ROOT/'resume_packing_classes_parallel.py'),str(out)],check=True)
        return
    # Same outer exact search and empty start; no warm packing or stored BKS.
    exact_names=names if suite_size else [f'ep3-20-{family}-R-90' for family in ('C','D','U')]
    for k,name in enumerate(exact_names):
        ins=instances[name]
        methods=['separation',class_method] if k%2==0 else [class_method,'separation']
        for method in methods:
            history=[]
            def progress(s):
                history.append(dict(seconds=s.elapsed_seconds,lower=s.objective,
                                    upper=s.objective_upper_bound,status=s.solver_status,
                                    cuts=s.benders_cuts,iterations=s.search_steps))
            t=time.monotonic()
            solution=exact_benders(ins,time_limit=args.exact_seconds,master_seconds=2,
                packing_seconds=args.oracle_seconds,workers=1,seed=0,use_bks=False,
                allow_rotations=args.rotations,packing_backend=method,progress_callback=progress)
            _validate(ins,solution,args.rotations)
            row=dict(instance=name,method=method,seconds=time.monotonic()-t,
                     lower=solution.objective,upper=solution.objective_upper_bound,
                     status=solution.solver_status,cuts=solution.benders_cuts,
                     iterations=solution.search_steps,history=history)
            exact.append(row);save();print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
    summary={m:{'counts':dict(Counter(r['status'] for r in results if r['method']==m)),
                'total_seconds':sum(r['seconds'] for r in results if r['method']==m)}
             for m in ('separation',class_method)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(16,12 if suite_size else 4.5))
    for m,color in [('separation','tab:blue'),(class_method,'tab:orange')]:
        rows=sorted((r for r in results if r['method']==m),key=lambda r:r['query'])
        axes[0].plot([r['query']+1 for r in rows],[r['seconds'] for r in rows],'.-',label=m,color=color,alpha=.8)
        for r in rows:
            if r['status']=='UNKNOWN':axes[0].plot(r['query']+1,r['seconds'],'x',color=color,markersize=9)
    axes[0].set(xlabel='Paired query',ylabel='End-to-end seconds',title='Feasibility queries (× = UNKNOWN)')
    axes[0].legend()
    for j,r in enumerate(exact):
        axes[1].plot([r['lower'],r['upper']],[j,j],'-o',color='tab:blue' if r['method']=='separation' else 'tab:orange')
    axes[1].set_yticks(range(len(exact)),[r['instance'].replace('ep3-20-','')+' / '+r['method'] for r in exact])
    axes[1].set(xlabel='Profit: feasible lower to certified upper',title=f'Exact Benders: {args.exact_seconds:g}s each')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    print(json.dumps({'complete':True,'summary':summary}),flush=True)


if __name__=='__main__':main()
