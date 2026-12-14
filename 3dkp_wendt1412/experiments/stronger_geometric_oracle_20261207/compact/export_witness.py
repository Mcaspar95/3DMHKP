from pathlib import Path
import json,sys
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r/'snapshots/after'))
from decomposed_archive.api import prepare
import csv
source=r/'inputs/ep3-20-F-C-50.3kp';raw=list(csv.reader(source.open()))
instance=dict(name='ep3-20-F-C-50',container=list(map(int,raw[0][1:4])),allow_rotations=True,items=[dict(id=x[1],dimensions=list(map(int,x[2:5])),profit=int(x[5]),copies=int(x[6])) for x in raw[1:] if x])
payload=prepare(instance);run=json.loads((r/'runs/ep3-20-F-C-50.rot1.decomposed.after.json').read_text())
assert run['status']=='OPTIMAL' and run['lower']==run['upper']==104724
out=dict(instance=instance,payload=payload,packing=run['result']['packing'],profit=run['lower'],reported_upper=run['upper'],upper_proof='CP-SAT master with exact geometric infeasibility cuts; see full run log',runtime_seconds=run['wall_seconds'],source_run='runs/ep3-20-F-C-50.rot1.decomposed.after.json')
(r/'results/new_optimum_witness.json').write_text(json.dumps(out,indent=2)+'\n')
print('Exported optimal packing witness:',len(out['packing']),'boxes, profit',out['profit'])
