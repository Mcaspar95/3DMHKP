"""Frozen end-to-end search comparison; frozen previous and new decomposed solver."""
from pathlib import Path
import sys,os,time,json,csv,math,hashlib,importlib.util,sysconfig,argparse,resource,copy,re
from fractions import Fraction
from types import SimpleNamespace
R=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('model',choices=['decomposed','integrated']);ap.add_argument('backend',choices=['before','after']);ap.add_argument('name');ap.add_argument('rotate',type=int);ap.add_argument('--seconds',type=float,default=60);ap.add_argument('--output',required=True);ap.add_argument('--empty-initial',action='store_true');args=ap.parse_args()
for key in ['PACKING_BOUNDS_LP_SECONDS','PACKING_BOUNDS_REUSE_LP','PACKING_BOUNDS_COMPACT_LP']:os.environ.pop(key,None)
os.environ['PACKING_BOUNDS_BACKEND']='native'
sys.path.insert(0,str(R/'snapshots'/args.backend))
lib=R/'engines'/args.backend/('_native_bounds'+sysconfig.get_config_var('EXT_SUFFIX'))
spec=importlib.util.spec_from_file_location('_native_bounds',lib);core=importlib.util.module_from_spec(spec);sys.modules['_native_bounds']=core;spec.loader.exec_module(core)
import native_packing_bounds as nb
import packing_bounds as pb
import packing_geometry as geometry
import packing_integrated as integrated
from decomposed_archive import exact as decomposed
from decomposed_archive.api import prepare
from ortools.sat.python import cp_model as cp
pb._dependencies()
path=R/'inputs'/(args.name+'.3kp');raw=[x for x in csv.reader(path.open()) if x];C=tuple(map(int,raw[0][1:4]));entries=[dict(id=x[1],dimensions=list(map(int,x[2:5])),profit=int(x[5]),copies=int(x[6])) for x in raw[1:]]
source=dict(name=args.name,container=C,items=entries,allow_rotations=bool(args.rotate));expanded=[(tuple(x['dimensions']),x['profit']) for x in entries for _ in range(x['copies'])]
data=dict(name=args.name,m=1,vehicles={0:C},items={i:d for i,(d,p) in enumerate(expanded)},revenues={i:p for i,(d,p) in enumerate(expanded)},allow_rotations=bool(args.rotate))
payload=pb.prepare_instance(data);arch_payload=prepare(source)
assert payload['items']==arch_payload['items'] and payload['container']==arch_payload['container']
# Exclude imports, library loading and one tiny solver warmup from search timing.
nb.build((3,3,3),[((2,2,2),1)],False,'enhanced')
warm=cp.CpModel();v=warm.new_bool_var('w');warm.maximize(v);solver=cp.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=0;solver.solve(warm)
oracle_records=[];traces=[];bound_records=[];matrices=[];role='integrated' if args.model=='integrated' else 'master';started=0;last_write=0
out=Path(args.output);status_path=out.with_suffix('.status.json')
def write(path,value):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def progress(event):
 global last_write
 t=time.perf_counter()
 if t-last_write>=1 or event.get('event') in ('root_bound','solve_started','finished','proof'):
  write(status_path,dict(state='running',model=args.model,backend=args.backend,name=args.name,rotate=bool(args.rotate),elapsed=t-started,event=event,completed_cp_calls=len(traces)))
  last_write=t
original_cp_solve=cp.CpSolver.solve

def monitored_solve(self,model,*a,**kw):
 logs=[]
 self.parameters.log_search_progress=True;self.parameters.log_to_stdout=False;self.log_callback=logs.append
 t=time.perf_counter();status=original_cp_solve(self,model,*a,**kw)
 text='\n'.join(logs)
 match=re.search(r'Starting search at ([0-9.]+)s',text)
 presolve=re.search(r'Starting presolve at ([0-9.]+)s',text)
 traces.append(dict(role=role,seconds=time.perf_counter()-t,finished=time.perf_counter()-started,status=self.status_name(status),branches=int(self.num_branches),conflicts=int(self.num_conflicts),deterministic_time=self.response_proto.deterministic_time,workers=int(self.parameters.num_search_workers),seed=int(self.parameters.random_seed),
                    search_start_seconds=float(match.group(1)) if match else None,
                    presolve_start_seconds=float(presolve.group(1)) if presolve else None,
                    stopped_after_presolve='Stopped after presolve' in text,solver_log=text))
 return status
cp.CpSolver.solve=monitored_solve
original_build=nb.build

def monitored_build(*a,**kw):
 t=time.perf_counter();result=original_build(*a,**kw);elapsed=time.perf_counter()-t
 p,A,b,meta=result;matrices.append(result)
 bound_records.append(dict(role=role,seconds=elapsed,rows=A.shape[0],columns=len(p),stage=a[3],upper=meta.get('candidates',{}).get('exact_lp_upper'),families=meta.get('candidates',{}).get('families')))
 return result
nb.build=monitored_build
original_oracle=decomposed.packing_oracle

def monitored_oracle(*a,**kw):
 global role
 saved=role;role='oracle'
 try:
  if args.backend=='after':kw['large_placement_strategy']='bar'
  t=time.perf_counter();answer=original_oracle(*a,**kw)
  oracle_records.append(dict(seconds=time.perf_counter()-t,selected=list(a[1]),**answer))
  return answer
 finally:role=saved

def construct(payload,stage,deadline=None):
 assert stage=='enhanced'
 p,A,b,meta=nb.build(payload['container'],payload['items'],payload['allow_rotations'],'enhanced',deadline=deadline)
 owners,dims=nb.orientations_for_model(payload['container'],payload['items'],payload['allow_rotations'])
 return SimpleNamespace(profits=p,A=A,b=b,owners=owners,orientations=dims,metadata=meta)
decomposed.construct=construct;decomposed.packing_oracle=monitored_oracle
started=time.perf_counter()
# Complete a deterministic initializer, rather than truncating it differently by timing.
initial=[] if args.empty_initial else geometry.greedy_packing(payload,math.inf);initial_seconds=time.perf_counter()-started
initial_lower=geometry.validate_packing(payload,initial);initial_hash=hashlib.sha256(json.dumps(initial,sort_keys=True).encode()).hexdigest()
remaining=args.seconds-(time.perf_counter()-started)
if remaining<=0:raise RuntimeError('Initialization exhausted search budget')
if args.model=='decomposed':
 decomposed.greedy_packing=lambda p,deadline:copy.deepcopy(initial)
 result=decomposed.solve_exact(source,time_limit=remaining,stage='enhanced',master_seconds=3,oracle_seconds=3,seed=0,progress=progress,oracle_backend='cp-sat')
else:
 result=integrated.solve(data,seconds=remaining,variant='enhanced',initial=initial,seed=0,progress=progress)
elapsed=time.perf_counter()-started
# Independent checks are outside the measured search interval.
assert geometry.validate_packing(payload,result['packing'])==result['lower_bound']
assert decomposed.validate_packing(arch_payload,result['packing'])==result['lower_bound']
assert initial_lower<=result['lower_bound']<=result['upper_bound']
for p,A,b,meta in matrices:
 if 'candidates' not in meta:continue
 cand=meta['candidates'];z=[Fraction(float(x)) for x in p];total=Fraction()
 for row,num,den in cand['root_lp_certificate']['multipliers']:
  lam=Fraction(num,den);assert lam>=0;total+=lam
  for k in range(A.indptr[row],A.indptr[row+1]):z[A.indices[k]]-=lam*int(A.data[k])/int(b[row])
 total+=sum(max(Fraction(),x) for x in z)
 assert total==Fraction(*cand['exact_lp_upper'])
roles={k:dict(calls=sum(t['role']==k for t in traces),branches=sum(t['branches'] for t in traces if t['role']==k),conflicts=sum(t['conflicts'] for t in traces if t['role']==k),seconds=sum(t['seconds'] for t in traces if t['role']==k)) for k in ['master','oracle','integrated']}
for t in traces:assert t['workers']==1 and t['seed']==0
record=dict(oracle_records=oracle_records,model=args.model,backend=args.backend,name=args.name,rotate=bool(args.rotate),limit=args.seconds,wall_seconds=elapsed,overrun_seconds=max(0,elapsed-args.seconds),initial_seconds=initial_seconds,initial_lower=initial_lower,initial_hash=initial_hash,initial_packing=initial,lower=result['lower_bound'],upper=result['upper_bound'],gap=(result['upper_bound']-result['lower_bound'])/max(1,result['lower_bound']),status=result['status'],branches=sum(x['branches'] for x in traces),conflicts=sum(x['conflicts'] for x in traces),role_totals=roles,cp_calls=traces,bound_builds=bound_records,validated=True,certificates_verified=True,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),native_sha256=hashlib.sha256((lib.parent/'native_bounds.cpp').read_bytes()).hexdigest(),result=result)
write(out,record);write(status_path,dict(state='complete',wall_seconds=elapsed,status=result['status'],lower=record['lower'],upper=record['upper'],gap=record['gap'],branches=record['branches']))
print(args.model,args.backend,args.name,args.rotate,round(elapsed,3),record['lower'],record['upper'],round(record['gap'],5),record['branches'],flush=True)
