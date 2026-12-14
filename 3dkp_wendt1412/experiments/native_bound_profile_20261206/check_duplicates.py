import sys,math,json,csv
from pathlib import Path
import native_packing_bounds as nb
name='ep3-60-F-C-50'
records=list(csv.reader((Path('/Users/admin/python/3dkp_cvrp/instances/Pisinger_Egeblad_09')/(name+'.3kp')).open()));C=tuple(map(int,records[0][1:4]));items=[]
for x in records[1:]:
 if x:items.extend([(tuple(map(int,x[2:5])),int(x[5]))]*int(x[6]))
p,A,b,meta=nb.build(C,items,True,'full');seen=set()
for i in range(A.shape[0]):
 w=list(map(int,A.data[A.indptr[i]:A.indptr[i+1]]));g=math.gcd(int(b[i]),*w)
 seen.add((int(b[i])//g,tuple(A.indices[A.indptr[i]:A.indptr[i+1]]),tuple(v//g for v in w)))
print(json.dumps(dict(rows=A.shape[0],unique=len(seen),duplicates=A.shape[0]-len(seen),stages=meta),indent=2))
