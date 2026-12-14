"""Diagnostic only: does Adam try to remove boxes from the certified tiling?"""
import json
from pathlib import Path
import mlx.core as mx
from continuous_3dkp import continuous_loss
ROOT=Path(__file__).resolve().parent
x=json.loads((ROOT/'experiments/trp20_certified_seed1/instance.json').read_text())
b=json.loads((ROOT/'experiments/trp20_certified_seed1/certificate.json').read_text())['packing']
c=x['container']
d=mx.array([[z/c[k] for k,z in enumerate(row['dimensions'])] for row in b])
r=mx.array([x['revenues'][str(row['id'])]/800 for row in b])
state=mx.array([[[*[z/c[k] for k,z in enumerate(row['position'])],1.] for row in b]])
rows=[]
for tau,beta in [(.03,0),(.0001,.5)]:
    g=mx.grad(continuous_loss)(state,d,r,mx.ones((10,)),mx.array(tau),mx.array(beta)).tolist()[0]
    rows.append({'tau':tau,'integrality':beta,'ids':[row['id'] for row in b],
                 'inclusion_gradients':[v[3] for v in g], 'position_gradients':[v[:3] for v in g],
                 'loss':continuous_loss(state,d,r,mx.ones((10,)),mx.array(tau),mx.array(beta)).item()})
output=ROOT/'experiments/trp20_convergence_300s/certificate_gradient_diagnostic.json'
output.write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
