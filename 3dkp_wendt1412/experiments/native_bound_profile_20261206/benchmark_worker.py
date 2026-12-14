"""One warmed, serial bound build; exact independent certification outside timing."""
from pathlib import Path
import sys,os,time,json,csv,hashlib,math,argparse,importlib.util,sysconfig
from fractions import Fraction
r=Path(__file__).resolve().parent;app=Path('/Users/admin/python/3dkp_cvrp')
ap=argparse.ArgumentParser();ap.add_argument('backend',choices=['python','before','after']);ap.add_argument('name');ap.add_argument('rotate',type=int);ap.add_argument('output');ap.add_argument('--seconds',type=float,default=60);ap.add_argument('--optional',action='store_true');args=ap.parse_args()
os.environ['PACKING_BOUNDS_LP_SECONDS']=str(args.seconds)
os.environ['PACKING_BOUNDS_REUSE_LP']='1';os.environ['PACKING_BOUNDS_COMPACT_LP']='1'
sys.path.append(str(app))
if args.backend=='python':
 sys.path.insert(0,str(r/'baseline/python'))
 import packing_bound_stack as engine
 import packing_bound_candidates as candidates
 import packing_bounds
 packing_bounds._dependencies()
 original=candidates._highs
 candidates._highs=lambda p,A,b,seconds=5:original(p,A,b,args.seconds if seconds==5 else seconds)
else:
 if args.backend=='before':
  path=r/'baseline'/('_native_bounds'+sysconfig.get_config_var('EXT_SUFFIX'))
  spec=importlib.util.spec_from_file_location('_native_bounds',path);module=importlib.util.module_from_spec(spec);sys.modules['_native_bounds']=module;spec.loader.exec_module(module)
 import native_packing_bounds as engine
families=(['fs20','fs40','lifting','covers','slp','phi_composed','ccm1'] if args.optional else ['fs20','fs40','lifting','covers','phi_composed'])
path=app/'instances/Pisinger_Egeblad_09'/(args.name+'.3kp');records=list(csv.reader(path.open()));C=tuple(map(int,records[0][1:4]));items=[]
for x in records[1:]:
 if x:items.extend([(tuple(map(int,x[2:5])),int(x[5]))]*int(x[6]))
engine.build((3,3,3),[((2,2,2),1)],False,'enhanced')
t=time.perf_counter();p,A,b,meta=engine.build(C,items,bool(args.rotate),'enhanced',candidate_families=families);elapsed=time.perf_counter()-t
c=meta['candidates'];z=[Fraction(float(x)) for x in p];total=Fraction()
for row,num,den in c['root_lp_certificate']['multipliers']:
 lam=Fraction(num,den);assert lam>=0;total+=lam
 for k in range(A.indptr[row],A.indptr[row+1]):z[A.indices[k]]-=lam*int(A.data[k])/int(b[row])
total+=sum(max(Fraction(),x) for x in z)
assert total==Fraction(*c['exact_lp_upper'])
digest=hashlib.sha256()
for a in [A.data,A.indices,A.indptr,b]:digest.update(a.tobytes())
out=dict(backend=args.backend,name=args.name,rotate=bool(args.rotate),seconds=elapsed,rows=A.shape[0],columns=len(p),upper=c['exact_lp_upper'],integer_upper=math.floor(total),certificate=c['root_lp_certificate'],independently_verified=True,matrix_hash=digest.hexdigest(),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),stages=[dict(family=s['family'],added=s['added_rows'],seconds=s['seconds']) for s in c['stages']])
Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
