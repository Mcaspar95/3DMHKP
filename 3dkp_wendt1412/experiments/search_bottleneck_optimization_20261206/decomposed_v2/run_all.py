from pathlib import Path
import subprocess,sys,json,hashlib,time,platform,datetime
import ortools,highspy,numpy,scipy
R=Path(__file__).resolve().parent
summary=R/'results/preflight_summary.json'
while not summary.exists():time.sleep(1)
assert json.loads(summary.read_text())['passed']==32
names=['ep3-20-F-C-50','ep3-40-U-R-90','ep3-60-F-C-50'];seconds=60
protocol=dict(names=names,rotations=[False,True],seconds=seconds,seed=0,workers=1,concurrent_runs=1,repeats=1,integrated_variant='enhanced',decomposed_source='archived packing-bounds-1.5.0, CP-SAT master + CP-SAT packing oracle',decomposed_adapter='Same enhanced-stack adapter as previous experiment; optimized version changes oracle formulation and continuous scheduling. Baseline is previous optimized native stack with old search.',oracle_policy_before='3-second initial calls doubled on UNKNOWN, rebuilding and restarting',oracle_policy_after='validated constructive packing, at most one second classical probe, then continuous normal-domain/cumulative fallback; valid partial packings improve the incumbent even on UNKNOWN',integrated_policy_after='exact integer row reduction, basic/sparse/certificate-support cuts plus full-stack scalar cap, bulk constraints, input fingerprint',solver_logging='enabled in both versions; logs buffered in memory and saved after timing',baseline_experiment='native_bound_search_20261206 after version',master_seconds=3,oracle_seconds=3,root_lp_seconds=5,families=['fs20','fs40','lifting','covers','phi_composed'],initialization='Same deterministic full greedy initializer generated inside timed search; identical packing hashes checked. No BKS or external incumbent.',included='initialization, bound construction, certificates, CP model construction, all master/oracle/geometry solving, row checking and solver callbacks',excluded='imports, input parsing, native loading/compilation, one tiny warmup, independent post-run certificate/packing checks',branch_metric='CP-SAT num_branches, summed across all solves and split by role; not unique B&B nodes',versions=dict(python=sys.version,platform=platform.platform(),ortools=ortools.__version__,highs=highspy.Highs().version(),numpy=numpy.__version__,scipy=scipy.__version__),source_hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['snapshots','engines','inputs','vendor'] for p in (R/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts},harness_hashes={name:hashlib.sha256((R/name).read_bytes()).hexdigest() for name in ['worker.py','preflight.py','run_all.py']})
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
