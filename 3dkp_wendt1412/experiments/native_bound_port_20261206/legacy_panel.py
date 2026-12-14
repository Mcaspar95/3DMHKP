from check_parity import *
import platform
names=[f'ep3-{n}-{s}' for n in (20,40,60) for s in ('C-C-50','D-C-90','F-C-50','L-C-90','U-R-90','U-C-90')]
results=[]
for name in names:
 for rotate in [False,True]:
  C,items=load(name,rotate);entry=compare(C,items,rotate,'full');entry['name']=name
  entry['volume_equal']=pc.exact_volume_upper(C,items)==nb.exact_volume_upper(C,items)
  assert entry['matrix_equal'] and entry['volume_equal']
  results.append(entry);(HERE/'results/legacy_panel.json').write_text(json.dumps(dict(results=results,native_sha256=hashlib.sha256((HERE/'src/native_bounds.cpp').read_bytes()).hexdigest()),indent=2))
print('COMPLETE',len(results),flush=True)
