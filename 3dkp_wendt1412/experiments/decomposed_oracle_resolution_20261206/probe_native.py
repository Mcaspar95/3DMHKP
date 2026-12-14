from pathlib import Path
import sys,json,time
sys.path.insert(0,'/Users/admin/python/3dkp_cvrp')
from direct_packing_class import direct_packing_class_oracle,library
r=Path(__file__).resolve().parent;library();out=[]
for x in json.loads((r/'targets.json').read_text()):
 stats={};p=x['payload'];instance=dict(items={i:tuple(d) for i,(d,v) in enumerate(p['items'])},allow_rotations=x['rotate'])
 status,boxes=direct_packing_class_oracle(instance,x['selected'],p['container'],time_limit=5,allow_rotations=x['rotate'],stats=stats)
 a=dict(name=x['name'],rotate=x['rotate'],status=status,stats=stats)
 out.append(a);print(a,flush=True)
(r/'probes/native.json').write_text(json.dumps(out,indent=2)+'\n')
