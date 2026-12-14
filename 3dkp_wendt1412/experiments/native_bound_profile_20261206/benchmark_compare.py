from pathlib import Path
import subprocess,sys,json,hashlib,platform,argparse
r=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--repeats',type=int,default=2);ap.add_argument('--seconds',type=float,default=60);ap.add_argument('--optional',action='store_true');ap.add_argument('--backends',nargs='+',default=['python','before','after']);ap.add_argument('--output',default='paired.json');args=ap.parse_args()
names=['ep3-20-F-C-50','ep3-40-U-R-90','ep3-60-F-C-50'];out=r/'results'/args.output
protocol=dict(families=(['fs20','fs40','lifting','covers','slp','phi_composed','ccm1'] if args.optional else ['fs20','fs40','lifting','covers','phi_composed']),repeats=args.repeats,seconds=args.seconds,optional=args.optional,backends=args.backends,serial=True,threads=1,platform=platform.platform(),python=sys.version,baseline_sha256=hashlib.sha256((r/'baseline/native_bounds.cpp').read_bytes()).hexdigest(),optimized_sha256=hashlib.sha256((r/'src/native_bounds.cpp').read_bytes()).hexdigest(),python_reference_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/'baseline/python').glob('*.py')},warmup_excluded=True,certificate_check_excluded=True)
results=[]
for repeat in range(args.repeats):
 for name in names:
  for rotate in [False,True]:
   offset=(repeat+len(results))%len(args.backends);order=args.backends[offset:]+args.backends[:offset]
   entry=dict(repeat=repeat,name=name,rotate=rotate,backends={})
   for backend in order:
    temp=r/'results/last_worker.json';cmd=[sys.executable,str(r/'benchmark_worker.py'),backend,name,str(int(rotate)),str(temp),'--seconds',str(args.seconds)]
    if args.optional:cmd.append('--optional')
    with (r/'results/worker.log').open('a') as log:subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    entry['backends'][backend]=json.loads(temp.read_text())
   results.append(entry);out.write_text(json.dumps(dict(protocol=protocol,results=results),indent=2)+'\n')
   print(repeat,name,rotate,{k:round(v['seconds'],3) for k,v in entry['backends'].items()},'integer caps',[v['integer_upper'] for v in entry['backends'].values()],flush=True)
print('COMPLETE',len(results),flush=True)
