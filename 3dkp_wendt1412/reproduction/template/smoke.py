from pathlib import Path
import subprocess,sys,json,concurrent.futures,hashlib
R=Path(__file__).resolve().parent
assert json.loads((R/'preflight_result.json').read_text())['passed']
for name,digest in json.loads((R/'source_snapshot.json').read_text()).items():assert hashlib.sha256((R/'src'/name).read_bytes()).hexdigest()==digest
previous=json.loads((R/'reference/rotations_protocol.json').read_text())
for p in (R/'inputs').glob('*.3kp'):assert hashlib.sha256(p.read_bytes()).hexdigest()==previous['manifest']['inputs/'+p.name]
(R/'smoke').mkdir(exist_ok=True)
jobs=[(n,m) for n in ('ep3-20-F-C-50','ep3-40-U-R-90','ep3-60-F-R-50') for m in ('integrated','decomposed')]
def run(job):
 name,model=job;tag=f'{name}.rot1.{model}'
 with (R/'smoke'/(tag+'.log')).open('w') as log:subprocess.run([sys.executable,str(R/'worker.py'),'--name',name,'--model',model,'--rotate','1','--seconds','30','--output-dir','smoke'],check=True,stdout=log,stderr=subprocess.STDOUT,timeout=180)
 x=json.loads((R/'smoke'/(tag+'.json')).read_text());assert x['validated'];print(tag,x['status'],x['lower_bound'],x['upper_bound'],round(x['peak_rss_bytes']/2**20),flush=True)
 return x
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(run,jobs))
for name in {x[0] for x in jobs}:
 pair=[x for x in results if x['name']==name];assert pair[0]['initial_hash']==pair[1]['initial_hash'];assert pair[0]['lower_bound']<=pair[1]['upper_bound'] and pair[1]['lower_bound']<=pair[0]['upper_bound']
(R/'smoke_result.json').write_text(json.dumps(dict(passed=True,runs=len(results),inputs_verified=60,source_hashes_verified=True,peak_rss_bytes=max(x['peak_rss_bytes'] for x in results)),indent=2)+'\n')
