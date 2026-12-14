"""One isolated, timed EP3 search with exact witness/certificate checks."""
from pathlib import Path
import sys,os,time,json,csv,math,hashlib,copy,argparse,resource,platform
from fractions import Fraction
R=Path(__file__).resolve().parent
if (R/'runtime.json').exists():os.environ['PACKING_HIGHS_LIBRARY']=json.loads((R/'runtime.json').read_text())['highs_library']
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PACKING_BOUNDS_BACKEND']='native'
sys.path.insert(0,str(R/'src'))
import native_packing_bounds as nb
import packing_bounds as pb
import packing_geometry as geometry
import packing_integrated as integrated
from packing_decomposed import exact as decomposed
from packing_decomposed.api import prepare
from ortools.sat.python import cp_model as cp
ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['integrated','decomposed'],required=True);ap.add_argument('--name',required=True);ap.add_argument('--rotate',type=int,required=True);ap.add_argument('--seconds',type=float,default=3600);ap.add_argument('--output-dir',default='runs');args=ap.parse_args()
folder=R/args.output_dir;folder.mkdir(parents=True,exist_ok=True)
tag=f'{args.name}.rot{args.rotate}.{args.model}';out=folder/(tag+'.json')
def write(path,value):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
path=R/'inputs'/(args.name+'.3kp');raw=[x for x in csv.reader(path.open()) if x]
C=tuple(map(int,raw[0][1:4]));entries=[dict(id=x[1],dimensions=list(map(int,x[2:5])),profit=int(x[5]),copies=int(x[6])) for x in raw[1:]]
source=dict(name=args.name,container=C,items=entries,allow_rotations=bool(args.rotate));expanded=[(tuple(x['dimensions']),x['profit']) for x in entries for _ in range(x['copies'])]
data=dict(name=args.name,m=1,vehicles={0:C},items={i:d for i,(d,p) in enumerate(expanded)},revenues={i:p for i,(d,p) in enumerate(expanded)},allow_rotations=bool(args.rotate))
payload=pb.prepare_instance(data);arch_payload=prepare(source)
assert payload['items']==arch_payload['items'] and payload['container']==arch_payload['container']
nb.build((3,3,3),[((2,2,2),1)],False,'enhanced')
warm=cp.CpModel();v=warm.new_bool_var('w');warm.maximize(v);solver=cp.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=0;solver.solve(warm)
traces=[];matrices=[];builds=[];oracle_records=[];role='integrated' if args.model=='integrated' else 'master';started=0;last_write=0
cp_log=(folder/(tag+'.cp.log')).open('w',buffering=1)
def progress(event):
 global last_write
 t=time.perf_counter()
 if t-last_write>=1 or event.get('event') in ('root_bound','solve_started','finished','proof'):
  write(folder/(tag+'.status.json'),dict(state='running',name=args.name,model=args.model,rotations=bool(args.rotate),elapsed=t-started,event=event,completed_cp_calls=len(traces)));last_write=t
original_cp=cp.CpSolver.solve

def monitored_cp(self,model,*a,**kw):
 self.parameters.log_search_progress=True;self.parameters.log_to_stdout=False;self.log_callback=lambda msg:cp_log.write(msg+'\n')
 cp_log.write(f'\nBEGIN {role} solve {len(traces)+1}\n');t=time.perf_counter();status=original_cp(self,model,*a,**kw)
 traces.append(dict(role=role,seconds=time.perf_counter()-t,status=self.status_name(status),branches=int(self.num_branches),conflicts=int(self.num_conflicts),deterministic_time=self.response_proto.deterministic_time,workers=int(self.parameters.num_search_workers),seed=int(self.parameters.random_seed)))
 return status
cp.CpSolver.solve=monitored_cp
original_build=nb.build
def monitored_build(*a,**kw):
 t=time.perf_counter();result=original_build(*a,**kw);p,A,b,meta=result;matrices.append(result)
 builds.append(dict(seconds=time.perf_counter()-t,rows=A.shape[0],columns=len(p),stage=a[3]))
 return result
nb.build=monitored_build
original_oracle=decomposed.packing_oracle
def monitored_oracle(*a,**kw):
 global role
 saved=role;role='oracle';t=time.perf_counter()
 try:
  result=original_oracle(*a,**kw)
  oracle_records.append(dict(seconds=time.perf_counter()-t,selected=list(a[1]),**{k:v for k,v in result.items() if k not in ('packing','incumbent')}))
  return result
 finally:role=saved
decomposed.packing_oracle=monitored_oracle
started=time.perf_counter();initial=geometry.greedy_packing(payload,math.inf);initial_seconds=time.perf_counter()-started
initial_lower=geometry.validate_packing(payload,initial);initial_hash=hashlib.sha256(json.dumps(initial,sort_keys=True).encode()).hexdigest()
remaining=args.seconds-(time.perf_counter()-started);assert remaining>0
if args.model=='decomposed':
 decomposed.greedy_packing=lambda p,deadline:copy.deepcopy(initial)
 result=decomposed.solve_exact(source,time_limit=remaining,stage='enhanced',master_seconds=3,oracle_seconds=3,seed=0,progress=progress,oracle_backend='cp-sat',oracle_large_placement_strategy='mim')
else:result=integrated.solve(data,seconds=remaining,variant='enhanced',initial=initial,seed=0,progress=progress)
elapsed=time.perf_counter()-started
assert geometry.validate_packing(payload,result['packing'])==result['lower_bound']
assert decomposed.validate_packing(arch_payload,result['packing'])==result['lower_bound']
assert initial_lower<=result['lower_bound']<=result['upper_bound']
certificates=[]
for p,A,b,meta in matrices:
 if 'candidates' not in meta:continue
 cand=meta['candidates'];z=[Fraction(float(x)) for x in p];total=Fraction()
 for row,num,den in cand['root_lp_certificate']['multipliers']:
  lam=Fraction(num,den);assert lam>=0;total+=lam
  for k in range(A.indptr[row],A.indptr[row+1]):z[A.indices[k]]-=lam*int(A.data[k])/int(b[row])
 total+=sum(max(Fraction(),x) for x in z)
 assert total==Fraction(*cand['exact_lp_upper'])
 certificates.append(dict(exact_upper=[total.numerator,total.denominator],checked=True,rows=A.shape[0],columns=A.shape[1]))
for t in traces:assert t['workers']==1 and t['seed']==0
rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1024 if platform.system()=='Linux' else 1)
record=dict(name=args.name,boxes=len(expanded),model=args.model,rotations=bool(args.rotate),limit=args.seconds,wall_seconds=elapsed,overrun_seconds=max(0,elapsed-args.seconds),initial_seconds=initial_seconds,initial_lower=initial_lower,initial_hash=initial_hash,initial_packing=initial,lower_bound=result['lower_bound'],upper_bound=result['upper_bound'],gap_percent=100*(result['upper_bound']-result['lower_bound'])/max(1,result['lower_bound']),status=result['status'],branches=sum(x['branches'] for x in traces),conflicts=sum(x['conflicts'] for x in traces),cp_calls=traces,bound_builds=builds,oracle_records=oracle_records,validated=True,certificates=certificates,peak_rss_bytes=rss,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),result=result)
write(out,record);write(folder/(tag+'.status.json'),dict(state='complete',wall_seconds=elapsed,status=result['status'],lower_bound=record['lower_bound'],upper_bound=record['upper_bound'],gap_percent=record['gap_percent'],branches=record['branches']))
cp_log.close();print(json.dumps({k:record[k] for k in ('name','model','rotations','status','lower_bound','upper_bound','gap_percent','wall_seconds','branches','peak_rss_bytes')}),flush=True)
