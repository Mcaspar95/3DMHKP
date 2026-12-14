from pathlib import Path
import sys,json,time
from fractions import Fraction
sys.path.insert(0,'/Users/admin/python/3dkp_cvrp')
import native_packing_bounds as nb
r=Path(__file__).resolve().parent;out=[]
nb.build((3,3,3),[((2,2,2),1)],False,'enhanced')
for x in json.loads((r/'targets.json').read_text()):
 if x['previous_status']!='UNKNOWN':continue
 items=[(x['payload']['items'][i][0],1) for i in x['selected']];t=time.perf_counter()
 p,A,b,meta=nb.build(x['payload']['container'],items,x['rotate'],'enhanced',deadline=t+10)
 q=Fraction(*meta['candidates']['exact_lp_upper']);z=[Fraction(1) for _ in p];cert=meta['candidates']['root_lp_certificate'];total=Fraction()
 for row,num,den in cert['multipliers']:
  lam=Fraction(num,den);total+=lam
  for k in range(A.indptr[row],A.indptr[row+1]):z[A.indices[k]]-=lam*int(A.data[k])/int(b[row])
 total+=sum(max(Fraction(),a) for a in z);assert total==q
 a=dict(name=x['name'],rotate=x['rotate'],n=len(items),upper=str(q),upper_float=float(q),infeasible=q<len(items),seconds=time.perf_counter()-t,rows=A.shape[0]);out.append(a);print(a,flush=True)
(r/'probes/subset.json').write_text(json.dumps(out,indent=2)+'\n')
