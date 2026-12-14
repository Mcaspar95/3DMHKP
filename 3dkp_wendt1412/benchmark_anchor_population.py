"""Comprehensive rotation-enabled EP60 comparison; never reads/writes a BKS.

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

POPULATIONS = {'p10':10, 'p20':20, 'p50':50, 'p100':100}
CONFIGS = {key:(.95,.3) for key in POPULATIONS}
METHODS = {key: ('anchor_sa','anchor_repair_simulated_annealing',
    dict(population_size=population,iterations=10**18,progress_interval=100,cooling_rate=1.,
         cotrans_probability=.3)) for key,population in POPULATIONS.items()}





def schedule_temperature(method, elapsed, budget, initial):
    """Wall-clock schedules: T0 to .001*T0; reheating retains populations."""
    fraction = min(1.0, max(0.0, elapsed/budget))
    if method == 'reheat4':
        fraction = (4*fraction) % 1.0 if fraction < 1 else 1.0
    return initial * .001**fraction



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
            assert sorted(d) == sorted(data['items'][i]), 'changed box dimensions'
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
    data['allow_rotations'] = True
    module, name, options = METHODS[args.method]
    mod = importlib.import_module(module)
    solver = getattr(mod, name)
    options = dict(options)
    path = Path(args.output)/args.method/f'seed{args.seed}.json'
    started = time.monotonic()
    cpu = resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime
    child_cpu = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime
    result = dict(method=args.method,seed=args.seed,seconds=args.seconds,options=options,
                  diagnostics=[],status='running',revenue=0,packing={'1':[]},history=[{'seconds':0,'revenue':0}],late_results=0)
    atomic(path,result)

    from adaptive_anchor_temperature import PopulationPlateauCooling, RevenueStagnation
    controller = PopulationPlateauCooling(window=100, patience=3, factor=CONFIGS[args.method][0])
    stagnation = RevenueStagnation(patience=300)
    result['adaptive_windows'] = controller.windows
    result['cooling_factor'] = CONFIGS[args.method][0]
    latest_metrics = {}
    def observe_metrics(metrics):
        latest_metrics.clear(); latest_metrics.update(metrics)


    def adaptive_control(sweep, average, temperature):
        count = len(controller.windows)
        updated = controller(sweep, average, temperature)
        if len(controller.windows) != count:
            controller.windows[-1]['seconds'] = time.monotonic()-started
        return updated

    reported_checkpoints = set()
    def publish(solution):
        elapsed = time.monotonic()-started
        for cutoff in (300,900):
            if elapsed >= cutoff and cutoff <= args.seconds and cutoff not in reported_checkpoints:
                atomic(path.parent/f'seed{args.seed}.checkpoint{cutoff}.json', dict(
                    method=args.method,seed=args.seed,cutoff_seconds=cutoff,
                    revenue=result['revenue'],packing=result['packing'],
                    history=[h for h in result['history'] if h['seconds']<=cutoff],
                    diagnostics=[d for d in result['diagnostics'] if d['seconds']<=cutoff],
                    observed_seconds=elapsed))
                reported_checkpoints.add(cutoff)
        if args.seconds > 0 and elapsed > args.seconds:
            result['late_results'] += 1
            return
        for candidate in (solution, getattr(solution,'best_feasible_solution',None)):
            if candidate is None: continue
            packing = {str(k):[dict(customer=p.customer,position=list(p.position),dims=list(p.dims)) for p in boxes]
                       for k,boxes in candidate.packing.items()}
            # Reject altered box shapes even in infeasible states.
            assert all(sorted(p['dims']) == sorted(data['items'][p['customer']]) for boxes in packing.values() for p in boxes)
            try: revenue = audit(data,packing)
            except AssertionError: continue
            if revenue > result['revenue']:
                result.update(revenue=revenue,packing=packing)
                result['history'].append(dict(seconds=elapsed,revenue=revenue))
                atomic(path,result)
        if not result['diagnostics'] or elapsed-result['diagnostics'][-1]['seconds'] >= 5:
            result['diagnostics'].append(dict(seconds=elapsed,temperature=getattr(solution,'temperature',None),acceptance_rate=getattr(solution,'acceptance_rate',None),steps=getattr(solution,'search_steps',None),mean_objective=getattr(solution,'population_average_objective',None),best_revenue=result['revenue'],search_metrics=dict(latest_metrics)))
        result['last_callback_seconds'] = elapsed
        result['steps'] = getattr(solution,'search_steps',None)
        atomic(path.with_suffix('.progress.json'),{k:v for k,v in result.items() if k not in ('packing','history','diagnostics','adaptive_windows')})

    try:
        if args.method == 'gurobi':
            model, variables = solver(data,verbose=False,allow_rotations=True)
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
            runtime_options = dict(options)
            runtime_options['population_temperature_control'] = adaptive_control
            runtime_options['diagnostics_observer'] = observe_metrics
            runtime_options['best_observer'] = lambda best: stagnation.observe(best.revenue)
            if args.method in ('hour_geometric','reheat4'):
                initial = max(1.0, sum(data['revenues'].values())*.05)
                runtime_options['temperature_control'] = lambda: schedule_temperature(args.method,time.monotonic()-started,args.seconds,initial)
            sol = solver(data,seed=args.seed,time_limit=args.seconds if args.seconds > 0 else None,
                         allow_rotations=True,progress_callback=publish,
                         stop_callback=lambda:time.monotonic()-started >= args.seconds,**runtime_options)
            publish(sol)
            result['solver_status'] = getattr(sol,'solver_status',None)
            result['steps'] = getattr(sol,'search_steps',None)
            result['objective_upper_bound'] = getattr(sol,'objective_upper_bound',None)
        result['final_search_metrics']=dict(latest_metrics)
        result['status']='complete'
        result['stop_reason']='wall_time_limit' if time.monotonic()-started >= args.seconds else 'iteration_limit'
        result['stagnation_seconds']=time.monotonic()-stagnation.last_improvement
        result['last_archive_improvement_seconds']=stagnation.last_improvement-started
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
        try: process.wait(timeout=seconds+30 if seconds > 0 else None)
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
        concurrency=4,population=POPULATIONS,configurations={m:dict(population=POPULATIONS[m],factor=CONFIGS[m][0],cooperation=CONFIGS[m][1]) for m in methods},cooling_window_sweeps=100,cooling_patience_windows=3,allow_rotations=True,upper_bound=OPTIMUM,reference_kind="fractional volume upper bound, not known optimum",schedule_definition="population_plateau: mean over nonoverlapping 100-sweep windows; three windows without a new best window mean at current temperature triggers T*=factor per configuration; reset observations after cooling; fixed wall budget; archive stagnation recorded only and never stops a run",instance=str(INSTANCE),instance_sha256=hashlib.sha256(INSTANCE.read_bytes()).hexdigest(),unavailable=unavailable,source_hashes=hashes,bks_sha256=bks_hash,
        options={m:METHODS[m][2] for m in methods}))
    # This targeted comparison has no constructor arms.
    atomic(output/'constructors.json',[])
    atomic(output/'constructor_failures.json',[])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run_job,output,m,seed,args.seconds) for seed in range(1,args.seeds+1) for m in methods]
        for future in futures:future.result()
    assert hashlib.sha256((BKS).read_bytes()).hexdigest()==bks_hash
    manifest=json.loads((output/'manifest.json').read_text())
    manifest['hard_wall_cap_seconds']=args.seconds if args.seconds > 0 else None
    manifest['stagnation_patience_seconds']=None
    manifest['seconds']=args.seconds
    atomic(output/'manifest.json',manifest)
    subprocess.run([sys.executable,str(ROOT/'plot_anchor_population.py'),str(output)],check=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='experiments/EP60_anchor_population_10800s')
    parser.add_argument('--seconds',type=float,default=10800)
    parser.add_argument('--seeds',type=int,default=4)
    parser.add_argument('--methods')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--method',choices=METHODS)
    parser.add_argument('--seed',type=int,default=1)
    args=parser.parse_args()
    if args.seconds <= 0: parser.error('--seconds must be positive')
    worker(args) if args.worker else main(args)
