import sys,time,csv,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/Users/admin/python/3dkp_cvrp')
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE/'reference'))
sys.path.append(str(ROOT))
import packing_bounds as pb
import packing_bound_stack as ps
import packing_bound_candidates as pc
import native_packing_bounds as nb
pb._dependencies()
def load(name,rotate):
    path=ROOT/'instances/Pisinger_Egeblad_09'/f'{name}.3kp'
    records=list(csv.reader(path.open()));C=tuple(map(int,records[0][1:4]));items=[]
    for r in records[1:]:
        if r:items.extend([(tuple(map(int,r[2:5])),int(r[5]))]*int(r[6]))
    return C,items

def compare(C,items,rot,stage,families=None):
    t=time.perf_counter();p,A,b,meta=ps.build(C,items,rot,stage,candidate_families=families);pytime=time.perf_counter()-t
    t=time.perf_counter();q,B,c,other=nb.build(C,items,rot,stage,candidate_families=families);native=time.perf_counter()-t
    same=A.shape==B.shape and np.array_equal(b,c) and (A!=B).nnz==0
    res=dict(stage=stage,rotations=rot,python_seconds=pytime,native_seconds=native,speedup=pytime/native,rows=A.shape[0],native_rows=B.shape[0],matrix_equal=same)
    if stage=='enhanced':
        res['python_cap']=meta['candidates']['exact_lp_upper'];res['native_cap']=other['candidates']['exact_lp_upper']
        res['families']=[(a['family'],a['added_rows'],b['added_rows'],a['exact_lp_upper']==b['exact_lp_upper']) for a,b in zip(meta['candidates']['stages'],other['candidates']['stages'])]
    print(res,flush=True)
    if not same and stage!='enhanced':
        print('first differences',[(i,A.getrow(i).toarray().tolist(),B.getrow(i).toarray().tolist(),b[i],c[i]) for i in range(min(A.shape[0],B.shape[0])) if b[i]!=c[i] or (A.getrow(i)!=B.getrow(i)).nnz][:1],flush=True)
    return res
if __name__=='__main__':
    if len(sys.argv)>1:
        C,items=load(sys.argv[1],True)
        compare(C,items,True,'enhanced')
    else:
        for rotate in [False,True]:
            for stage in ps.STAGES:compare((9,8,7),[((4,8,7),2),((5,3,7),4),((5,5,2),8),((5,5,5),10)],rotate,stage)
