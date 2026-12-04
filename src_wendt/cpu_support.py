"""Standalone output and independent feasibility checks."""
import json
import math
from pathlib import Path


def flatten(value):
    if isinstance(value,(list,tuple)):
        for item in value:yield from flatten(item)
    else:yield value


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)


def audit(instance,packing):
    seen=set();profit=0
    for vehicle,boxes in packing.items():
        cap=instance['vehicles'][int(vehicle)]
        for i,b in enumerate(boxes):
            customer=b['customer'];p=b['position'];d=b['dims']
            assert customer in instance['items'] and customer not in seen
            seen.add(customer)
            assert len(p)==len(d)==3 and all(math.isfinite(v) for v in p+d)
            base=instance['items'][customer]
            assert sorted(d)==sorted(base)
            if not instance.get('allow_rotations',True):assert tuple(d)==tuple(base)
            assert all(0<=p[a] and p[a]+d[a]<=cap[a] for a in range(3))
            for other in boxes[i+1:]:
                q=other['position'];e=other['dims']
                assert any(p[a]+d[a]<=q[a] or q[a]+e[a]<=p[a] for a in range(3))
            profit+=instance['revenues'][customer]
    return profit


def audit_xyz(instance,result):
    boxes=[dict(customer=b['customer'],position=b['position'],dims=b['dimensions']) for b in result['packing']]
    assert audit(instance,{'1':boxes})==result['profit']
