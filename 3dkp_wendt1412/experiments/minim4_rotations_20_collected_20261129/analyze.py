"""Verify collected files and integer packings; prepare report data."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE / 'src'))
from packing_bounds.exact import prepare, validate_packing

collection = json.loads((HERE / 'collection.json').read_text())
manifest = json.loads((HERE / 'manifest.json').read_text())
for name, digest in collection['sha256'].items():
    assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
manifest_checked = 0
for name, digest in manifest.items():
    if (HERE / name).exists():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
        manifest_checked += 1

paper = json.loads((ROOT / 'experiments/ep3_60_consolidated_20261128/paper_table8.json').read_text())
(HERE / 'paper_table8.json').write_text(json.dumps(paper, indent=2) + '\n')
fixed = {}
for r in json.loads((ROOT / 'experiments/full_stack_improved_native_20_fixed_300s_20261124/results.json').read_text()):
    if r['method'] != 'cp_sat':
        continue
    p = ROOT / f"experiments/full_stack_cpsat_unlimited_fixed_20261124/runs/{r['name']}.result.json"
    if p.exists():
        r = json.loads(p.read_text())
    assert r['status'] == 'OPTIMAL' and r['lower_bound'] == r['upper_bound'] and not r['rotations']
    fixed[r['name']] = r['lower_bound']

results = sorted(json.loads((HERE / 'results.json').read_text()), key=lambda r: r['name'])
assert len(results) == len({r['name'] for r in results}) == 20
assert {r['name'] for r in results} == {p.stem for p in (HERE / 'inputs').glob('*.3kp')}
rows = []
for r in results:
    name = r['name']
    assert r == json.loads((HERE / 'runs' / f'{name}.integrated.json').read_text())
    assert r['rotations'] and r['solver_workers'] == 1 and r['seed'] == 0
    assert r['validated'] and r['status'] in ('OPTIMAL', 'TIME_LIMIT')
    with (HERE / 'inputs' / f'{name}.3kp').open() as f:
        data = list(csv.reader(f))
    instance = dict(name=name, container=list(map(int, data[0][1:4])), allow_rotations=True,
                    items=[dict(id=x[1], dimensions=list(map(int, x[2:5])), profit=int(x[5]), copies=int(x[6])) for x in data[1:] if x])
    payload = prepare(instance)
    assert validate_packing(payload, r['packing']) == r['lower_bound']
    initial = validate_packing(payload, r['initial_packing'])
    assert initial <= r['lower_bound'] <= r['upper_bound']
    assert (r['status'] == 'OPTIMAL') == (r['lower_bound'] == r['upper_bound'])
    gap = (r['upper_bound'] - r['lower_bound']) / r['lower_bound'] * 100
    assert math.isclose(r['gap'], gap / 100, abs_tol=1e-9)
    rows.append(dict(name=name, paper_best=paper[name]['best'], paper_upper=paper[name]['bound'],
                     fixed_optimum=fixed[name], lower_bound=r['lower_bound'], upper_bound=r['upper_bound'],
                     gap_percent=gap, status=r['status'], seconds=r['seconds'], initial_profit=initial,
                     gain_over_fixed_percent=100*(r['lower_bound']/fixed[name]-1)))

summary = dict(completed=len(rows), optimal=sum(r['status']=='OPTIMAL' for r in rows),
               time_limit=sum(r['status']=='TIME_LIMIT' for r in rows),
               mean_gap_percent=sum(r['gap_percent'] for r in rows)/len(rows),
               max_gap_percent=max(r['gap_percent'] for r in rows),
               above_fixed_optimum=sum(r['lower_bound']>r['fixed_optimum'] for r in rows),
               equal_fixed_optimum=sum(r['lower_bound']==r['fixed_optimum'] for r in rows),
               below_fixed_optimum=sum(r['lower_bound']<r['fixed_optimum'] for r in rows),
               completed_utc=collection['phase']['completed_utc'], collected_utc=collection['collected_utc'],
               verified_collection_files=len(collection['sha256']), verified_manifest_files=manifest_checked,
               validated_final_packings=20, validated_initial_packings=20,
               gap_definition='100 * (rotation UB - rotation best) / rotation best',
               comparison_caveat='Historical paper bounds and fixed optima concern a different, fixed-orientation feasible set; they are not rotation upper bounds.')
(HERE / 'report_rows.json').write_text(json.dumps(rows, indent=2)+'\n')
(HERE / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary, indent=2))
for r in rows:
    print(r['name'], r['lower_bound'], r['upper_bound'], f"{r['gap_percent']:.2f}%", f"{r['seconds']:.2f}s", 'fixed', r['fixed_optimum'])
