"""Serial paired comparison. Cold compilation excluded; one HiGHS worker."""
from check_parity import *
import platform,argparse,statistics
from fractions import Fraction
ap=argparse.ArgumentParser();ap.add_argument('--repeats',type=int,default=1);ap.add_argument('--optional',action='store_true');ap.add_argument('--subset',action='store_true');ap.add_argument('--output');args=ap.parse_args()
import os
os.environ['PACKING_BOUNDS_LP_SECONDS']='60'
original_highs=pc._highs
pc._highs=lambda p,A,b,seconds=5: original_highs(p,A,b,60 if seconds==5 else seconds)
names=[f'ep3-{n}-{s}' for n in (20,40,60) for s in ('C-C-50','D-C-90','F-C-50','L-C-90','U-R-90','U-C-90')]
if args.subset:names=['ep3-20-F-C-50','ep3-40-U-R-90','ep3-60-F-C-50']
families=pc.FAMILIES if args.optional else pc.DEFAULT_FAMILIES
out=HERE/'results'/(args.output or ('optional.json' if args.optional else 'repeated.json' if args.repeats>1 else 'panel.json'))
results=[]
protocol=dict(names=names,rotations=[False,True],families=families,repeats=args.repeats,workers=1,concurrent_instances=1,python=sys.version,platform=platform.platform(),highs=__import__('highspy').Highs().version(),compiler_flags='-O3 -std=c++17 -ffp-contract=off',compilation_excluded=True,root_lp_limit_seconds=60,reason_for_extended_lp_limit='Avoid wall-clock cutoff differences during semantic parity comparison; both backends receive the same limit',reference_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/'reference').glob('*.py')},native_source_sha256=hashlib.sha256((HERE/'src/native_bounds.cpp').read_bytes()).hexdigest())
# Warm imports, native loading, and solver before measurement.
nb.build((3,3,3),[((2,2,2),1)],False,'enhanced');ps.build((3,3,3),[((2,2,2),1)],False,'enhanced')
for repeat in range(args.repeats):
 for name in names:
  for rotate in [False,True]:
   C,items=load(name,rotate);computed={};timings={}
   for backend in (['python','native'] if (repeat+len(results))%2==0 else ['native','python']):
    start=time.perf_counter();computed[backend]=(ps if backend=='python' else nb).build(C,items,rotate,'enhanced',candidate_families=families);timings[backend]=time.perf_counter()-start
   p,A,b,meta=computed['python'];q,B,c,other=computed['native'];pm=meta['candidates'];nm=other['candidates'];same=A.shape==B.shape and np.array_equal(b,c) and (A!=B).nnz==0
   entry=dict(name=name,rotate=rotate,repeat=repeat,timings=timings,speedup=timings['python']/timings['native'],matrix_equal=same,rows=A.shape[0],native_rows=B.shape[0],python_upper=pm['exact_lp_upper'],native_upper=nm['exact_lp_upper'],certificate_equal=pm['root_lp_certificate']==nm['root_lp_certificate'],volume_equal=pc.exact_volume_upper(C,items)==nb.exact_volume_upper(C,items),input_sha256=hashlib.sha256((ROOT/'instances/Pisinger_Egeblad_09'/f'{name}.3kp').read_bytes()).hexdigest(),stages=[dict(family=a['family'],python_rows=a['added_rows'],native_rows=b['added_rows'],exact_bound_equal=a['exact_lp_upper']==b['exact_lp_upper'],python_seconds=a['seconds'],native_seconds=b['seconds']) for a,b in zip(pm['stages'],nm['stages'])])
   # Independent exact check of the native final certificate on the native matrix.
   residual=[Fraction(x) for x in q];total=Fraction()
   for row,num,den in nm['root_lp_certificate']['multipliers']:
    lam=Fraction(num,den);total+=lam
    for k in range(B.indptr[row],B.indptr[row+1]):residual[B.indices[k]]-=lam*int(B.data[k])/int(c[row])
   total+=sum(max(Fraction(),x) for x in residual)
   entry['independent_certificate_verified']=total==Fraction(*nm['exact_lp_upper'])
   assert entry['independent_certificate_verified']
   results.append(entry);out.write_text(json.dumps(dict(protocol=protocol,results=results),indent=2)+'\n')
   print(name,rotate,'rows',same,'cap',pm['exact_lp_upper']==nm['exact_lp_upper'],'speedup',round(entry['speedup'],3),flush=True)
print('COMPLETE',len(results),flush=True)
