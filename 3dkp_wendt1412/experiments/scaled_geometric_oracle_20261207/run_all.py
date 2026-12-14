from pathlib import Path
import subprocess,sys,json,hashlib,time,platform,datetime
import ortools,highspy,numpy,scipy
R=Path(__file__).resolve().parent
summary=R/'results/preflight_summary.json'
while not summary.exists():time.sleep(1)
assert json.loads(summary.read_text())['passed']==32
names=['ep3-20-F-C-50','ep3-40-U-R-90','ep3-60-F-C-50'];seconds=60
protocol=dict(names=names,rotations=[False,True],seconds=seconds,seed=0,workers=1,concurrent_runs=1,repeats=1,model='decomposed',stage='enhanced',baseline_experiment='oracle_stronger/compact snapshots/after (installed 7 December 2026); source hashes verified against application',oracle_policy_before='validated greedy partial, 1 second classical probe, complete type-aggregated 3D MIM placements below 30000 columns; MIM coordinates otherwise',oracle_policy_after='same fast paths and 3D placements; explicit large_placement_strategy=bar enables complete 2D MIM columns, lazy exact bar inequalities, native conservative height scales and exact vertical scheduling; MIM coordinate fallback on construction guards; LP screen disabled',master_policy_after='unchanged current master: profit-ordered type prefixes, orientation order, shape-count packing cache and canonical infeasible cores',master_seconds=3,root_lp_seconds=5,initialization='Same deterministic full greedy initializer generated inside timed search; identical packing hashes checked. No BKS or external incumbent.',included='initialization, bound construction, certificates, model construction, all master/oracle/geometry solving, row checking and solver callbacks',excluded='imports, input parsing, native loading/compilation, one tiny warmup, independent post-run certificate/packing checks',solver_logging='enabled in both versions, buffered in memory and saved after timing',branch_metric='CP-SAT num_branches summed across solves, not unique search-tree nodes',versions=dict(python=sys.version,platform=platform.platform(),ortools=ortools.__version__,highs=highspy.Highs().version(),numpy=numpy.__version__,scipy=scipy.__version__),source_hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['snapshots','engines','inputs','vendor'] for p in (R/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts},harness_hashes={name:hashlib.sha256((R/name).read_bytes()).hexdigest() for name in ['worker.py','preflight.py','run_all.py']})
(R/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
pairs=[]
for case,(name,rotate) in enumerate((n,rot) for n in names for rot in [False,True]):
 models=['decomposed']
 for index,model in enumerate(models):
  order=['before','after'] if (case+index)%2==0 else ['after','before'];versions={}
  for version in order:
   tag=f'{name}.rot{int(rotate)}.{model}.{version}'
   status=dict(state='running',name=name,rotate=rotate,model=model,backend=version,completed_pairs=len(pairs),started=datetime.datetime.now(datetime.timezone.utc).isoformat())
   (R/'results/RUNNING.json').write_text(json.dumps(status,indent=2)+'\n')
   path=R/'runs'/(tag+'.json')
   with (R/'runs'/(tag+'.log')).open('w') as log:
    subprocess.run([sys.executable,str(R/'worker.py'),model,version,name,str(int(rotate)),'--seconds',str(seconds),'--output',str(path)],check=True,stdout=log,stderr=subprocess.STDOUT,timeout=seconds+60)
   result=json.loads(path.read_text());versions[version]=result
   print(tag,round(result['wall_seconds'],3),result['status'],result['lower'],result['upper'],round(100*result['gap'],3),result['branches'],flush=True)
  before,after=versions['before'],versions['after']
  assert before['initial_hash']==after['initial_hash'] and before['input_sha256']==after['input_sha256']
  assert before['lower']<=after['upper'] and after['lower']<=before['upper']
  fields=['status','wall_seconds','overrun_seconds','lower','upper','gap','branches','conflicts','role_totals','initial_hash','initial_lower','bound_builds','validated','certificates_verified']
  pair=dict(name=name,rotate=rotate,model=model,before={k:before[k] for k in fields},after={k:after[k] for k in fields},proven_runtime_speedup=before['wall_seconds']/after['wall_seconds'] if before['status']==after['status']=='OPTIMAL' else None)
  pairs.append(pair);(R/'results/pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
  print('PAIR COMPLETE',len(pairs),flush=True)
(R/'results/RUNNING.json').write_text(json.dumps(dict(state='complete',pairs=len(pairs)),indent=2)+'\n')
print('COMPLETE',len(pairs),flush=True)
