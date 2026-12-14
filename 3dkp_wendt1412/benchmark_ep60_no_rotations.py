"""Comprehensive fixed-orientation EP60 comparison; never reads/writes a BKS.

Each run has its own process; four runs share the machine. GPU runs share Metal.
Wall budget includes initialization and C compilation, excludes Python imports.
Only independently audited, within-budget feasible incumbents are scored.
"""
import argparse
import concurrent.futures
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import signal
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
INSTANCE = ROOT/'instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'
BKS = INSTANCE.with_suffix('.bks.json')
# A rigorous volume-only fractional-knapsack upper bound, NOT an optimum.
from fractions import Fraction
from math import prod, ceil
from instance_io import load_instance
_reference = load_instance(INSTANCE, m=1, gamma=0)
_capacity = prod(_reference['vehicles'][1]); _bound = Fraction(0)
for _i in sorted(_reference['items'], key=lambda i: Fraction(int(_reference['revenues'][i]),prod(_reference['items'][i])), reverse=True):
    _volume = prod(_reference['items'][_i]); _take = min(_capacity,_volume)
    _bound += Fraction(int(_reference['revenues'][_i])*_take,_volume); _capacity -= _take
OPTIMUM = ceil(_bound)  # legacy plotting variable; always labelled upper bound

METHODS = {
    'integrated': ('integrated_search', 'integrated_search', {}),
    'persistent': ('persistent_search', 'persistent_search', {}),
    'cooperative_persistent': ('population_persistent', 'population_persistent_search', {'population_size':20}),
    'sandwich': ('sandwich_search', 'sandwich_search', {'inner_population_size':20}),
    'ghost_sandwich': ('ghost_truck_search', 'ghost_sandwich_search', {'inner_population_size':20}),
    'genetic': ('metaheuristics', 'genetic_algorithm', {'population_size':20,'generations':10**9,'progress_interval':20}),
    'tabu': ('metaheuristics', 'tabu_search', {'iterations':10**9,'progress_interval':50}),
    'sa_native': ('metaheuristics', 'simulated_annealing', {'population_size':20,'iterations':10**9,'parallel_workers':1,'absolute_backend':'native','progress_interval':100}),
    'anchor_sa': ('anchor_sa', 'anchor_repair_simulated_annealing', {'population_size':20,'iterations':10**9,'progress_interval':100}),
    'vlsi_sa': ('vlsi_sa', 'vlsi_blend_simulated_annealing', {'population_size':20,'iterations':10**9,'progress_interval':100}),
    'historical_ga': ('compare_knapsack_heuristics', 'historical_genetic_algorithm', {'population_size':20,'progress_interval':100}),
    'historical_hybrid': ('historical_hybrid', 'historical_hybrid_ga', {'population_size':20,'master_iterations':10**9}),
    'exact_benders': ('exact_benders', 'exact_benders', {'workers':1,'use_bks':False}),
    'gurobi': ('3dkp_cvrp', 'build_multi_truck_model', {}),
    'mlx_ga': ('mlx_ga', 'mlx_genetic_algorithm', {'population_size':20,'generations':10**9,'progress_interval':50}),
    'sa_mlx': ('metaheuristics', 'simulated_annealing', {'population_size':20,'iterations':10**9,'parallel_workers':1,'absolute_backend':'mlx','progress_interval':100}),
    'force_box': ('metaheuristics', 'simulated_annealing', {'population_size':20,'iterations':10**9,'parallel_workers':1,'absolute_backend':'mlx','force_acceptance':'box','progress_interval':100}),
    'force_packing': ('metaheuristics', 'simulated_annealing', {'population_size':20,'iterations':10**9,'parallel_workers':1,'absolute_backend':'mlx','force_acceptance':'packing','progress_interval':100}),
}


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def audit(data, packing):
    """Scalar check independent of solver validity labels/geometry kernels."""
    seen = set()
    revenue = 0
    for vehicle, boxes in packing.items():
        container = data['vehicles'][int(vehicle)]
        for index, box in enumerate(boxes):
            i, p, d = box['customer'], box['position'], box['dims']
            assert i not in seen, 'duplicate customer'
            seen.add(i)
            assert tuple(d) == tuple(data['items'][i]), 'rotated or changed box'
            assert all(0 <= p[a] and p[a]+d[a] <= container[a] for a in range(3)), 'wall violation'
            for other in boxes[index+1:]:
                q, e = other['position'], other['dims']
                assert any(p[a]+d[a] <= q[a] or q[a]+e[a] <= p[a] for a in range(3)), 'overlap'
            revenue += data['revenues'][i]
    assert revenue <= OPTIMUM
    return revenue


def worker(args):
    from instance_io import load_instance
    from metaheuristics import Solution
    data = load_instance(INSTANCE, m=1, gamma=0)
    data['allow_rotations'] = False
    module, name, options = METHODS[args.method]
    mod = importlib.import_module(module)
    solver = getattr(mod, name)
    options = dict(options)
    path = Path(args.output)/args.method/f'seed{args.seed}.json'
    started = time.monotonic()
    cpu = resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime
    child_cpu = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime
    result = dict(method=args.method,seed=args.seed,seconds=args.seconds,options=options,
                  status='running',revenue=0,packing={'1':[]},history=[{'seconds':0,'revenue':0}],late_results=0)
    atomic(path,result)

    def publish(solution):
        elapsed = time.monotonic()-started
        if elapsed > args.seconds:
            result['late_results'] += 1
            return
        for candidate in (solution, getattr(solution,'best_feasible_solution',None)):
            if candidate is None: continue
            packing = {str(k):[dict(customer=p.customer,position=list(p.position),dims=list(p.dims)) for p in boxes]
                       for k,boxes in candidate.packing.items()}
            # Reject rotation leakage even in infeasible states.
            assert all(tuple(p['dims']) == tuple(data['items'][p['customer']]) for boxes in packing.values() for p in boxes)
            try: revenue = audit(data,packing)
            except AssertionError: continue
            if revenue > result['revenue']:
                result.update(revenue=revenue,packing=packing)
                result['history'].append(dict(seconds=elapsed,revenue=revenue))
                atomic(path,result)
        result['last_callback_seconds'] = elapsed
        result['steps'] = getattr(solution,'search_steps',None)
        atomic(path.with_suffix('.progress.json'),{k:v for k,v in result.items() if k not in ('packing','history')})

    try:
        if args.method == 'gurobi':
            model, variables = solver(data,verbose=False,allow_rotations=False)
            model.Params.Threads = 1
            model.Params.Seed = args.seed
            model.Params.TimeLimit = max(.001,args.seconds-(time.monotonic()-started))
            model.optimize()
            result['solver_status'] = model.Status
            if model.SolCount:
                from metaheuristics import Placement
                packed = mod.extract_packing_solution_by_vehicle(data,variables)
                packing = {k:[Placement(b['i'],tuple(round(x) for x in b['pos']),tuple(b['dims'])) for b in boxes] for k,boxes in packed.items()}
                served=[p.customer for boxes in packing.values() for p in boxes]
                revenue=sum(data['revenues'][i] for i in served)
                sol=Solution(revenue,revenue,0,{1:[0,*served,0]},packing,served,(),())
                publish(sol)
        else:
            if args.method == 'historical_hybrid':
                # A single truck has no reassignment alternatives: give its one
                # historical GA call the full remaining budget, not default .1s.
                options['local_search_seconds'] = max(.01, args.seconds-2)
            sol = solver(data,seed=args.seed,time_limit=args.seconds,
                         allow_rotations=False,progress_callback=publish,
                         stop_callback=lambda:time.monotonic()-started >= args.seconds,**options)
            publish(sol)
            result['solver_status'] = getattr(sol,'solver_status',None)
            result['steps'] = getattr(sol,'search_steps',None)
            result['objective_upper_bound'] = getattr(sol,'objective_upper_bound',None)
        result['status']='complete'
    except Exception:
        result['status']='failed'
        result['error']=traceback.format_exc()
    result['elapsed_seconds']=time.monotonic()-started
    usage=resource.getrusage(resource.RUSAGE_SELF); children=resource.getrusage(resource.RUSAGE_CHILDREN)
    result['cpu_seconds']=usage.ru_utime+usage.ru_stime-cpu+children.ru_utime+children.ru_stime-child_cpu
    result['upper_bound_gap_percent']=100*(OPTIMUM-result['revenue'])/OPTIMUM
    audit(data,result['packing'])
    atomic(path,result)


def run_job(output,method,seed,seconds):
    path=output/method/f'seed{seed}.json'
    if path.exists() and json.loads(path.read_text()).get('status')=='complete':return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.log').open('w') as log:
        process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker','--method',method,
            '--seed',str(seed),'--seconds',str(seconds),'--output',str(output)],stdout=log,stderr=subprocess.STDOUT,
            start_new_session=True,env={**os.environ,'MPLCONFIGDIR':'/private/tmp/trp20-mpl','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        try: process.wait(timeout=seconds+30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        if not path.exists():
            atomic(path,dict(method=method,seed=seed,status='failed',error='Worker exited before checkpoint; see log'))
        else:
            result=json.loads(path.read_text())
            if result['status']=='running':
                result['status']='guard_stopped';result['exit_code']=process.returncode;atomic(path,result)
    print(method,seed,json.loads(path.read_text())['status'],flush=True)


def main(args):
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    methods=args.methods.split(',') if args.methods else list(METHODS)
    unavailable = {}
    if 'gurobi' in methods and importlib.import_module('3dkp_cvrp').gp is None:
        methods.remove('gurobi')
        unavailable['gurobi'] = 'gurobipy is not installed; no licensed Gurobi run available'
    snapshot=output/'source_snapshot';snapshot.mkdir(exist_ok=True)
    hashes={}
    for p in [*ROOT.glob('*.py'),ROOT/'native_decoder.c']:
        content=p.read_bytes();(snapshot/p.name).write_bytes(content);hashes[p.name]=hashlib.sha256(content).hexdigest()
    shutil.copytree(ROOT/'SOURCE', snapshot/'SOURCE', dirs_exist_ok=True)
    shutil.copy2(INSTANCE,output/'instance.json')
    bks_hash=hashlib.sha256((BKS).read_bytes()).hexdigest()
    atomic(output/'manifest.json',dict(seconds=args.seconds,seeds=list(range(1,args.seeds+1)),methods=methods,
        concurrency=4,population=20,allow_rotations=False,upper_bound=OPTIMUM,reference_kind="fractional volume upper bound, not known optimum",instance=str(INSTANCE),instance_sha256=hashlib.sha256(INSTANCE.read_bytes()).hexdigest(),unavailable=unavailable,source_hashes=hashes,bks_sha256=bks_hash,
        options={m:METHODS[m][2] for m in methods}))
    # Constructors are measured as one-shot baselines, separately from timed methods.
    from constructive_heuristics import HEURISTICS,run_heuristic
    from instance_io import load_instance
    data=load_instance(INSTANCE,m=1,gamma=0);data['allow_rotations']=False
    baseline=[]; constructor_failures=[]
    for name in HEURISTICS:
        for seed in range(1,args.seeds+1):
            try:
                sol=run_heuristic(data,name,seed=seed)
            except Exception as exc:
                constructor_failures.append(dict(method=name,seed=seed,error=str(exc)))
                continue
            packing={str(k):[dict(customer=p.customer,position=p.position,dims=p.dims) for p in boxes] for k,boxes in sol.packing.items()}
            baseline.append(dict(method=name,seed=seed,revenue=audit(data,packing),seconds=sol.elapsed_seconds,packing=packing))
    atomic(output/'constructors.json',baseline)
    atomic(output/'constructor_failures.json',constructor_failures)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run_job,output,m,seed,args.seconds) for m in methods for seed in range(1,args.seeds+1)]
        for future in futures:future.result()
    assert hashlib.sha256((BKS).read_bytes()).hexdigest()==bks_hash
    subprocess.run([sys.executable,str(ROOT/'plot_ep60_no_rotations.py'),str(output)],check=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='experiments/EP60_all_methods_no_rotations_900s')
    parser.add_argument('--seconds',type=float,default=900)
    parser.add_argument('--seeds',type=int,default=4)
    parser.add_argument('--methods')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--method',choices=METHODS)
    parser.add_argument('--seed',type=int,default=1)
    args=parser.parse_args()
    worker(args) if args.worker else main(args)
