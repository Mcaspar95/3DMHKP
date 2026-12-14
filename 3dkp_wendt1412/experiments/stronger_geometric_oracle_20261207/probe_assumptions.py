from pathlib import Path
import sys,json,time
r=Path(__file__).resolve().parent
while not (r/'compact/results/probe-20.json').exists():time.sleep(1)
sys.path.insert(0,str(r/'snapshots/after'));sys.path.insert(0,str(r/'candidates'))
from assumption_placement import packing_oracle
x=json.loads((r/'targets.json').read_text())[1];start=time.perf_counter();z=packing_oracle(x['payload'],x['selected'],15)
a=dict(seconds=time.perf_counter()-start,**z);print(a,flush=True);(r/'probes/assumptions.json').write_text(json.dumps(a,indent=2)+'\n')
