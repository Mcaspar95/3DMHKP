from pathlib import Path
import sys,os,time,json,csv,hashlib,argparse
import native_packing_bounds as nb
r=Path(__file__).parent
ap=argparse.ArgumentParser();ap.add_argument('--output',default='baseline_profile.json');ap.add_argument('--seconds',type=float,default=60);ap.add_argument('--names',nargs='*',default=['ep3-20-F-C-50','ep3-40-U-R-90','ep3-60-F-C-50']);args=ap.parse_args()
os.environ['PACKING_BOUNDS_LP_SECONDS']=str(args.seconds)
def load(name):
 records=list(csv.reader((Path('/Users/admin/python/3dkp_cvrp/instances/Pisinger_Egeblad_09')/(name+'.3kp')).open()));C=tuple(map(int,records[0][1:4]));items=[]
 for x in records[1:]:
  if x:items.extend([(tuple(map(int,x[2:5])),int(x[5]))]*int(x[6]))
 return C,items
nb.build((3,3,3),[((2,2,2),1)],False,'enhanced')
results=[]
for name in args.names:
 for rotate in [False,True]:
  C,items=load(name);nb.core.profile_start()
  t=time.perf_counter()
  try:p,A,b,meta=nb.build(C,items,rotate,'enhanced');elapsed=time.perf_counter()-t
  finally:profile=nb.core.profile_stop();records=nb.core.profile_records()
  entry=dict(name=name,rotate=rotate,seconds=elapsed,profile=profile,solves=records,upper=meta['candidates']['exact_lp_upper'],rows=A.shape[0],columns=len(p))
  results.append(entry);(r/'results'/args.output).write_text(json.dumps(dict(source_sha256=hashlib.sha256((r/'src/native_bounds.cpp').read_bytes()).hexdigest(),lp_limit=args.seconds,results=results),indent=2)+'\n')
  print(name,rotate,round(elapsed,3),{k:round(v['seconds'],3) for k,v in profile.items()},flush=True)
