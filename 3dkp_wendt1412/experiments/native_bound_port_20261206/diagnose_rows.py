from check_parity import *
from collections import Counter
C,items=load('ep3-60-F-C-50',False)
p,A,b,meta=ps.build(C,items,False,'enhanced');q,B,c,other=nb.build(C,items,False,'enhanced')
def rows(A,b):
 return [(int(b[i]),tuple(zip(A.indices[A.indptr[i]:A.indptr[i+1]].tolist(),map(int,A.data[A.indptr[i]:A.indptr[i+1]])))) for i in range(A.shape[0])]
a=rows(A,b);v=rows(B,c);delta=[i for i in range(len(a)) if a[i]!=v[i]]
report=dict(name='ep3-60-F-C-50',rotate=False,row_count=len(a),different_row_positions=delta,row_multiset_equal=Counter(a)==Counter(v),python_only=list((Counter(a)-Counter(v)).items()),native_only=list((Counter(v)-Counter(a)).items()),stages=[dict(family=x['family'],python_axis_maps=x['axis_maps'],native_axis_maps=y['axis_maps'],python_added=x['added_rows'],native_added=y['added_rows']) for x,y in zip(meta['candidates']['stages'],other['candidates']['stages'])])
(HERE/'results/row_difference.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
