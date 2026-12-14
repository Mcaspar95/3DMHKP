"""Build a fixed-orientation TRP20 instance with a checkable optimum of 2900."""
import argparse
from fractions import Fraction
import hashlib
import json
from math import prod
from pathlib import Path
import random
from spring_3dkp_experiment import valid

ROOT=Path(__file__).resolve().parent


def build(seed, output):
    source=ROOT/'instances/TRP/trickpack_first11.json'
    packing_source=ROOT/'instances/TRP/E-n51-29.exact.bks.json'
    raw=json.loads(source.read_text());saved=json.loads(packing_source.read_text())['solution']['packing']['1']
    container=raw['container'];original={i:raw['items'][str(i)] for i in range(1,11)}
    revenues={i:raw['revenues'][str(i)] for i in range(1,11)}
    remaining=set(original);certificate=[];items={}
    for box in saved:
        matches=[i for i in sorted(remaining) if sorted(original[i])==sorted(box['dims'])]
        assert matches
        i=matches[0];remaining.remove(i)
        items[i]=box['dims'][:]
        certificate.append({'id':i,'position':box['position'][:],'dimensions':items[i]})
    assert not remaining
    certificate.sort(key=lambda b:b['id'])
    positions=[b['position'] for b in certificate];dims=[b['dimensions'] for b in certificate]
    assert valid(positions,[True]*10,dims,container)
    assert sum(prod(d) for d in dims)==prod(container)==6264
    density=Fraction(100,216)
    assert sum(revenues.values())==2900
    assert all(Fraction(revenues[i],prod(items[i]))==density for i in items)
    rng=random.Random(seed)
    for i in range(11,21):
        while True:
            d=[rng.randint(2,12),rng.randint(2,12),rng.randint(2,10)]
            if 216<=prod(d)<=864:break
        items[i]=d;revenues[i]=rng.randint(1,99)
        assert Fraction(revenues[i],prod(d))<density
    assert all(Fraction(revenues[i],prod(items[i]))<=density for i in items)
    assert density*prod(container)==2900
    instance={'name':f'TRP20 fixed orientations, certified optimum 2900, seed {seed}',
              'm':1,'gamma':0,'container':container,'coords':{str(i):[0,0] for i in range(21)},
              'items':{str(i):items[i] for i in sorted(items)},'revenues':{str(i):revenues[i] for i in sorted(revenues)},
              'benchmark_metadata':{'seed':seed,'rotations_allowed':False,'known_optimum':2900,
                                    'original_input_dimensions':original,
                                    'orientation_note':'Original boxes fixed to their orientations in the verified tiling.',
                                    'added_dimensions':'Uniform independent integer proposals: x,y in [2,12], z in [2,10]; reject unless volume in [216,864].',
                                    'added_revenues':'Independent uniform integers 1 through 99.'}}
    # Counterexample: ten tiny boxes at revenue 99 fit where one original 100 box stood.
    removed=next(b for b in certificate if revenues[b['id']]==100)
    others=[b for b in certificate if b is not removed]
    cells=[[removed['position'][0]+x,removed['position'][1]+y,removed['position'][2]]
           for x in range(removed['dimensions'][0]) for y in range(removed['dimensions'][1])][:10]
    assert len(cells)==10
    assert valid([b['position'] for b in others]+cells,[True]*19,
                 [b['dimensions'] for b in others]+[[1,1,1]]*10,container)
    counter={'removed_original_box':removed['id'],'added_boxes':[{'position':p,'dimensions':[1,1,1],'revenue':99} for p in cells],
             'retained_original_boxes':others,'verified_revenue':2800+990}
    output.mkdir(parents=True,exist_ok=True)
    if (output/'instance.json').exists():raise RuntimeError('Refusing to overwrite a benchmark')
    (output/'instance.json').write_text(json.dumps(instance,indent=2)+'\n')
    evidence={'optimum':2900,'lower_bound':2900,'upper_bound':2900,'container_volume':6264,
              'revenue_density_bound':{'numerator':density.numerator,'denominator':density.denominator},
              'packing':certificate,'strict_geometry_validated':True,
              'upper_bound_argument':'For any feasible selection S: sum revenues <= (100/216) sum volumes <= (100/216)*6264 = 2900.',
              'instance_sha256':hashlib.sha256((output/'instance.json').read_bytes()).hexdigest(),
              'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,packing_source]},
              'solver_status_not_used':'Only coordinates are taken from the saved file; feasibility and the volume upper bound are checked independently.'}
    (output/'certificate.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (output/'counterexample.json').write_text(json.dumps(counter,indent=2)+'\n')
    (output/'generator_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (output/'README.md').write_text('''# Certified TRP20 test instance

The first ten boxes have total revenue 2900 and volume 6264, exactly equal to
29 × 18 × 12. Their coordinate certificate is checked directly for bounds,
non-overlap, and unchanged box shapes. Their orientations are frozen to that
certificate, so this benchmark requires no rotations. These differ from some
of the orientations listed in TRP10.txt. Revenues use the project JSON scaling
of 100 times the values in TRP10.txt.

Ten random boxes are added, with integer revenue 1–99 and volume 216–864.
All original boxes have revenue/volume = 100/216. Every added box has strictly
lower revenue/volume. Thus every feasible selection has revenue at most
(100/216) × container volume = 2900. The ten-box coordinate certificate achieves
2900, proving optimality without relying on a solver status or a literature value.
Any solution containing an added box has strictly smaller revenue than 2900.

Revenue below 100 alone is insufficient. counterexample.json verifies a packing
with nine original boxes worth 2800 plus ten unit cubes worth 99 each, placed
inside the cavity of one removed 100-revenue box: total 3790.

Use instance.json as solver input. certificate.json is verification evidence;
do not warm-start benchmark solvers from its coordinates. Current spring code
uses positive clearance, which must be disabled or treated appropriately before
testing a zero-slack tiling: contact is permitted by the actual packing problem.
''')
    print('Verified lower bound = upper bound = 2900; counterexample revenue = 3790')
    print('Added boxes:',[(i,items[i],revenues[i]) for i in range(11,21)])
    print(output)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/trp20_certified_seed1')
    args=parser.parse_args();build(args.seed,args.output)
