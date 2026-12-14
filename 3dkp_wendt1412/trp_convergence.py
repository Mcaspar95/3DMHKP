"""Four-seed 300s convergence comparison against a certified TRP20 optimum."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
INSTANCE=ROOT/'experiments/trp20_certified_seed1/instance.json'
METHODS=['continuous','binary_sa','cycles']

def worker(args):
    import continuous_3dkp as solver
    from instance_io import load_instance
    original=solver.extract_solution
    telemetry={'start':None,'last':0.,'best':0.,'solution':None,'history':[]}
    def extract(instance, positions, strengths, **kwargs):
        snapped=[[[round(v) if abs(v-round(v))<=1e-4 else v for v in box] for box in row] for row in positions]
        result=original(instance,snapped,strengths,**kwargs)
        if telemetry['start'] is not None:
            elapsed=time.perf_counter()-telemetry['start']
            if telemetry['solution'] is None or result.objective>telemetry['best']:
                telemetry['best']=result.objective
                telemetry['solution']=result
                telemetry['history'].append({'seconds':elapsed,'profit':result.objective})
            if elapsed-telemetry['last']>=30:
                print(json.dumps({'seconds':elapsed,'best':telemetry['best']}),flush=True)
                checkpoint={'method':args.method,'seed':args.seed,'profit':telemetry['best'],
                            'elapsed_seconds':elapsed,'history':telemetry['history'],
                            'packing':telemetry['solution'].packing_as_dicts(),
                            'checkpoint_kind':'feasible incumbent only; not resumable optimizer state'}
                temporary=args.output/f'{args.method}_seed{args.seed}.checkpoint.tmp'
                temporary.write_text(json.dumps(checkpoint))
                temporary.replace(args.output/f'{args.method}_seed{args.seed}.checkpoint.json')
                telemetry['last']=elapsed
        return result
    solver.extract_solution=extract
    if args.method=='cycles':
        import trp_spring_worker as spring
        args.worker='cycles'
        spring.worker(args)
        return
    instance=load_instance(args.instance,gamma=0)
    solver.solve(instance,method=args.method,seconds=30,max_steps=10,population=20,seed=0)
    telemetry['start']=time.perf_counter()
    solution,stats=solver.solve(instance,method=args.method,seconds=args.seconds,population=20,seed=args.seed)
    result={'method':args.method,'seed':args.seed,'profit':solution.objective,'packing':solution.packing_as_dicts(),**stats}
    (args.output/f'{args.method}_seed{args.seed}.json').write_text(json.dumps(result,indent=2))
    print(args.method,args.seed,solution.objective,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,default=300)
    parser.add_argument('--instance',type=Path,default=INSTANCE)
    parser.add_argument('--optimum',type=int,default=2900)
    parser.add_argument('--label',default='TRP20')
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/trp20_convergence_300s')
    parser.add_argument('--method',choices=METHODS);parser.add_argument('--seed',type=int,default=1)
    args=parser.parse_args()
    if args.method: worker(args);return
    args.output.mkdir(parents=True,exist_ok=False)
    snapshot=args.output/'source_snapshot';snapshot.mkdir()
    files=['trp_convergence.py','trp_spring_worker.py','continuous_3dkp.py','spring_3dkp_experiment.py','mlx_relaxation.py','mlx_force_sa.py','mlx_feasible_archive.py','metaheuristics.py','instance_io.py']
    hashes={}
    for name in files:
        data=(ROOT/name).read_bytes();(snapshot/name).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
    (snapshot/'instance.json').write_bytes(args.instance.read_bytes())
    (args.output/'manifest.json').write_text(json.dumps({'label':args.label,'instance':str(args.instance.resolve()),'seconds_per_run':args.seconds,'seeds':[1,2,3,4],'population':20,'methods':METHODS,'workers':4,'shared_gpu':True,'optimum':args.optimum,'snap_distance':1e-4,'clearance':0,'rotation':False,'source_sha256':hashes,'instance_sha256':hashlib.sha256(args.instance.read_bytes()).hexdigest(),'initialization':'Uniform random positions and strengths; cycles starts from the same extracted feasible subsets. No certificate coordinates.','repair':'Adam and binary SA use existing deletion extraction, not fed back; cycles requires entire proposed selection feasible. Near-integer extraction shared.'},indent=2))
    def launch(job):
        method,seed=job
        with (args.output/f'{method}_seed{seed}.log').open('w') as f:
            result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--method',method,'--seed',str(seed),'--seconds',str(args.seconds),'--instance',str(args.instance.resolve()),'--optimum',str(args.optimum),'--label',args.label,'--output',str(args.output)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
        if result.returncode: raise RuntimeError(f'{method} seed {seed} failed')
        print(method,seed,'completed',flush=True)
    # Each method gets four concurrent seeds on the same shared GPU.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(launch,[(m,s) for m in METHODS for s in [1,2,3,4]]))
if __name__=='__main__':main()
