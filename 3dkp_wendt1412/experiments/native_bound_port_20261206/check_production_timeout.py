from check_parity import *
from fractions import Fraction
C,items=load('ep3-20-U-R-90',True)
t=time.perf_counter();p,A,b,meta=nb.build(C,items,True,'enhanced');elapsed=time.perf_counter()-t
c=meta['candidates'];residual=[Fraction(x) for x in p];upper=Fraction()
for row,num,den in c['root_lp_certificate']['multipliers']:
 lam=Fraction(num,den);upper+=lam
 for k in range(A.indptr[row],A.indptr[row+1]):residual[A.indices[k]]-=lam*int(A.data[k])/int(b[row])
upper+=sum(max(Fraction(),x) for x in residual)
assert upper==Fraction(*c['exact_lp_upper'])
r=dict(native_source_sha256=hashlib.sha256((HERE/'src/native_bounds.cpp').read_bytes()).hexdigest(),name='ep3-20-U-R-90',rotate=True,root_limit=5,seconds=elapsed,rows=A.shape[0],exact_upper=c['exact_lp_upper'],certificate_independently_verified=True,status=c['root_lp_certificate']['status'],families=[s['family'] for s in c['stages']])
(HERE/'results/production_timeout.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
