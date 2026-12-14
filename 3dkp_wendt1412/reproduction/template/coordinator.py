"""Durable parallel benchmark queue; atomic status, no repeated completed jobs."""
from pathlib import Path
import subprocess,sys,os,time,json,hashlib,datetime,platform,argparse
R=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--models',nargs='+',default=['integrated','decomposed']);ap.add_argument('--rotations',nargs='+',type=int,default=[0,1]);ap.add_argument('--seconds',type=int,default=3600);ap.add_argument('--parallel',type=int,default=48);args=ap.parse_args()
assert set(args.models)<={'integrated','decomposed'} and set(args.rotations)<={0,1}
assert json.loads((R/'preflight_result.json').read_text())['passed']
assert json.loads((R/'smoke_result.json').read_text())['passed']
try:os.nice(5)
except OSError:pass
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
for name in ('runs','logs','output/pdf'):(R/name).mkdir(parents=True,exist_ok=True)
import numpy,scipy,ortools,highspy

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(path,value):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def available():
 return next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('src','inputs','reference','tests') for p in (R/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
files.update({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py') if p.name!='report.py'})
runtime=json.loads((R/'runtime.json').read_text())
assert hashlib.sha256(Path(runtime['highs_library']).read_bytes()).hexdigest()==runtime['library_sha256']
protocol=dict(runtime=runtime,started_utc=utc(),host=platform.node(),machine=platform.machine(),python=sys.version,versions=dict(numpy=numpy.__version__,scipy=scipy.__version__,ortools=ortools.__version__,highs=highspy.Highs().version()),models=args.models,rotations=args.rotations,seconds_per_run=args.seconds,seed=0,solver_workers=1,max_concurrent=args.parallel,memory_reserve_GiB=24,estimated_active_memory_cap_GiB=200,phase_barriers=False,stage='enhanced',decomposed_large_placement_strategy='mim',initialization='Same fresh deterministic greedy packing within each timed run; no saved incumbents or historical upper bounds',included='Initialization, bound/model construction, presolve, search, in-search witness checks',excluded='Imports, native loading/compilation, tiny warmup, independent final witness and exact rational certificate checks',branch_metric='Sum of CP-SAT branch counters across solves; not unique nodes',memory_weights='GiB: integrated rotating 20/40/60 = 3/5/8; other jobs = 2; admission also requires 24 GiB free',hardware=subprocess.check_output(['lscpu'],text=True),source_hashes=files)
if not (R/'protocol.json').exists():write(R/'protocol.json',protocol)
else:
 old=json.loads((R/'protocol.json').read_text())
 for key in ('models','rotations','seconds_per_run','source_hashes'):assert old[key]==protocol[key],key
 protocol=old
families=sorted(p.name.removeprefix('ep3-20-').removesuffix('.3kp') for p in (R/'inputs').glob('ep3-20-*.3kp'))
jobs=[]
for family in families:
 for rot in args.rotations:
  for model in args.models:
   for n in (20,40,60):
    name=f'ep3-{n}-{family}';tag=f'{name}.rot{rot}.{model}'
    weight={20:3,40:5,60:8}[n] if model=='integrated' and rot else 2
    jobs.append(dict(name=name,model=model,rotate=rot,boxes=n,tag=tag,weight=weight))
write(R/'jobs.json',jobs)
completed=[];failed=[];pending=[];active={};peak_active=0
for job in jobs:
 path=R/'runs'/(job['tag']+'.json')
 if path.exists():
  x=json.loads(path.read_text());assert x['validated'] and x['limit']==args.seconds;completed.append(job['tag'])
 else:pending.append(job)
while pending or active:
 for tag,(job,proc,log,t) in list(active.items()):
  code=proc.poll()
  if code is None and time.monotonic()-t>args.seconds+300:
   proc.terminate()
   try:proc.wait(10)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
   code=proc.returncode
  if code is not None:
   log.close();del active[tag]
   path=R/'runs'/(tag+'.json')
   if code==0 and path.exists():
    x=json.loads(path.read_text());assert x['validated'];completed.append(tag);print(utc(),'DONE',tag,x['status'],x['lower_bound'],x['upper_bound'],flush=True)
   else:failed.append(dict(tag=tag,returncode=code));print(utc(),'FAILED',tag,code,flush=True)
 while pending and len(active)<args.parallel and available()>24*2**30:
  total=sum(x[0]['weight'] for x in active.values())
  index=next((i for i,j in enumerate(pending) if total+j['weight']<=200),None)
  if index is None:break
  job=pending.pop(index);tag=job['tag'];log=(R/'logs'/(tag+'.log')).open('w')
  cmd=[sys.executable,str(R/'worker.py'),'--name',job['name'],'--model',job['model'],'--rotate',str(job['rotate']),'--seconds',str(args.seconds)]
  proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  active[tag]=(job,proc,log,time.monotonic());print(utc(),'START',tag,proc.pid,flush=True)
 peak_active=max(peak_active,len(active))
 write(R/'status.json',dict(state='running',updated_utc=utc(),total=len(jobs),completed=len(completed),failed=failed,pending=len(pending),active=[dict(**job,pid=proc.pid,elapsed=time.monotonic()-t) for job,proc,log,t in active.values()],peak_concurrent=peak_active,available_memory_GiB=available()/2**30))
 if pending or active:time.sleep(5)
write(R/'status.json',dict(state='complete' if not failed else 'completed_with_failures',updated_utc=utc(),total=len(jobs),completed=len(completed),failed=failed,pending=0,active=[],peak_concurrent=peak_active))
print(utc(),'QUEUE COMPLETE',len(completed),'failed',len(failed),flush=True)
if (R/'report.py').exists():
 with (R/'report.log').open('w') as log:
  code=subprocess.call([sys.executable,str(R/'report.py')],stdout=log,stderr=subprocess.STDOUT)
 write(R/'report_status.json',dict(returncode=code,finished_utc=utc()))
