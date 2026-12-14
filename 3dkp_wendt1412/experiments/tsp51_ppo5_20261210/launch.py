import hashlib,json,os,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent
assert not (R/'launch.json').exists()
manifest=dict(instance='eil51',distances='unrounded float64 Euclidean',neighborhood='uniform nonadjacent edge-pair 2-opt; symmetric segment reversal',
    initial_tours='random Fisher-Yates permutation; same per solver seed',episode_seconds=5.,decisions=20,interval_seconds=.25,
    actor_inference_inside_budget=True,learning_outside_budget=True,terminal_reward='negative best tour length / 100; zero intermediate rewards',
    optimum_not_available_to_agent=True,training_episodes_per_learner=1024,calibration_episodes_per_arm=128,
    model_seeds=[101,202],arms=['prior','scratch'],validation_seeds=list(range(82001,82009)),comparison_seeds=list(range(74001,74065)),
    checkpoints_episodes=[0,128,256,512,768,1024],cores=[2,3,4,5,6,7,8,10],controller_core=11,
    prior=json.loads((R/'prior.json').read_text()),planned_audited_runs=5760,
    selection='validation mean terminal length; final checkpoint evaluated separately; test seeds never used for selection',
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.iterdir() if p.suffix in ['.py','.c','.so','.tsp']})
(R/'manifest.json').write_text(json.dumps(manifest,indent=2))
with (R/'coordinator.log').open('w') as f:
    p=subprocess.Popen(['taskset','-c','11',sys.executable,str(R/'driver.py')],cwd=R,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
record=dict(pid=p.pid,started_unix=time.time(),estimated_seconds=4100)
(R/'launch.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
