import concurrent.futures, json, os, subprocess, sys, time
from pathlib import Path
R=Path(__file__).resolve().parent
jobs=[(kind,seed) for kind in ['raw_direct','normalized_direct','remaining'] for seed in [701,702,703]]

def worker(item):
    core,(kind,seed)=item
    with (R/f'{kind}_{seed}.log').open('w') as stream:
        subprocess.run(['taskset','-c',str(core),sys.executable,str(R/'experiment.py'),'fit',
            '--kind',kind,'--seed',str(seed)],stdout=stream,stderr=subprocess.STDOUT,check=True,
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    print(json.dumps(dict(completed=kind,seed=seed,time=time.time())),flush=True)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(9) as pool:
        list(pool.map(worker,enumerate(jobs)))
    print('All nine offline fits complete.',flush=True)
