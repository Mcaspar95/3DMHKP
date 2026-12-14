"""Standard-library-only geometric/lower-bound check; not an UNSAT proof checker."""
from pathlib import Path
import json,itertools
r=Path(__file__).resolve().parent;x=json.loads((r/'results/new_optimum_witness.json').read_text());p=x['payload'];C=p['container'];seen=set();profit=0
for a in x['packing']:
 i=a['item'];assert type(i) is int and i not in seen;seen.add(i)
 pos=a['position'];d=a['dimensions'];original,value=p['items'][i]
 assert all(type(v) is int for v in [*pos,*d])
 assert tuple(d) in (set(itertools.permutations(original)) if p['allow_rotations'] else {tuple(original)})
 assert all(t>=0 and t+s<=c for t,s,c in zip(pos,d,C))
 assert int(value)==value;profit+=int(value)
for a,b in itertools.combinations(x['packing'],2):
 assert any(a['position'][k]+a['dimensions'][k]<=b['position'][k] or b['position'][k]+b['dimensions'][k]<=a['position'][k] for k in range(3))
assert profit==x['profit']==104724
print('Independent integer check passed: valid packing with profit',profit)
