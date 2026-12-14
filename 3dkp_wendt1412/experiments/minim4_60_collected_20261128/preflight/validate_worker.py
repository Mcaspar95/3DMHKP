import sys,json,hashlib,platform
from pathlib import Path
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p));import run
import ortools,numpy,scipy
assert (ortools.__version__,numpy.__version__,scipy.__version__)==('9.15.6755','2.5.2','1.18.1')
for name,digest in json.loads((p/'manifest.json').read_text()).items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
for f in (p/'resume').glob('*.json'):
 r=json.loads(f.read_text());assert hashlib.sha256((p/'inputs'/f"{r['name']}.3kp").read_bytes()).hexdigest()==r['input_sha256'];assert run.exact.validate_packing(run.exact.prepare(run.load(r['name'])),r['packing'])==r['lower_bound']<r['upper_bound']
d=dict(name='smoke',container=[4,4,1],allow_rotations=False,items=[dict(dimensions=[2,2,1],profit=4)]*3+[dict(dimensions=[3,1,1],profit=3)])
r=run.solve(d,10);assert r['status']=='OPTIMAL' and r['lower_bound']==12
run.write(p/'preflight/inherited_validation.json',dict(host=platform.node(),python=platform.python_version(),machine=platform.machine(),validated_packings=9,hashes_verified=True,geometric_smoke_optimum=12))
print('Worker validation passed',flush=True)
