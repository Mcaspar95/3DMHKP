"""Validate final pilot geometry, pairing, source identity and budgets."""
import hashlib
import json
from pathlib import Path
from screen import HERE,ROOT,load,write
from packing_bounds import prepare_instance
from packing_geometry import validate_packing

folder=HERE/'pilot'
protocol=json.loads((folder/'protocol.json').read_text())
results=json.loads((folder/'results.json').read_text())
assert len(results)==len(protocol['names'])*2*len(protocol['variants'])
groups={}
for r in results:
    data,checksum=load(r['name'],r['rotations']);payload=prepare_instance(data)
    assert checksum==protocol['inputs'][r['name']]
    assert validate_packing(payload,r['packing'])==r['lower_bound']<=r['upper_bound']
    assert r['stats']['workers']==1 and r['budget_seconds']==protocol['seconds_per_run']
    if r['status']=='OPTIMAL':assert r['lower_bound']==r['upper_bound']
    groups.setdefault((r['name'],r['rotations']),[]).append(r)
for key,rs in groups.items():
    assert len(rs)==len(protocol['variants'])
    assert len({r['initial_packing_sha256'] for r in rs})==1
    assert len({r['initial_lower'] for r in rs})==1
for name,digest in protocol['sources'].items():
    assert hashlib.sha256((folder/'src'/name).read_bytes()).hexdigest()==digest
out=dict(passed=True,runs=len(results),paired_case_modes=len(groups),validated_packings=len(results),
         workers=1,max_elapsed=max(r['seconds'] for r in results),
         setup_over_budget=[dict(name=r['name'],rotations=r['rotations'],variant=r['variant'],seconds=r['seconds'])
                            for r in results if r['seconds']>r['budget_seconds']+1],
         source_hashes_verified=True)
write(HERE/'pilot_verification.json',out)
print(json.dumps(out,indent=2))
