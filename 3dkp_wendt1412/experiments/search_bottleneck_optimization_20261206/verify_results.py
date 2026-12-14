"""Audit the frozen benchmark artifacts without rerunning timed searches."""
from pathlib import Path
import hashlib
import json

R = Path(__file__).resolve().parent
protocol = json.loads((R / 'protocol.json').read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for path, expected in protocol['source_hashes'].items():
    assert digest(R / path) == expected, path
for path, expected in protocol['harness_hashes'].items():
    assert digest(R / path) == expected, path
before=(R/'engines/before/native_bounds.cpp').read_text()
after=(R/'engines/after/native_bounds.cpp').read_text()
a=after.index('// Exact CP-SAT row preprocessing.')
b=after.index('PYBIND11_MODULE(',a)
restored=after[:a]+after[b:]
restored=restored.replace('  m.def("cp_rows", &cp_rows);\n','')
assert restored==before, 'Bound-generation code changed unexpectedly'
pairs = json.loads((R / 'results/pairs.json').read_text())
assert len(pairs) == 12
cases = {}
count = 0
for pair in pairs:
    a, b = pair['before'], pair['after']
    assert a['lower'] <= b['upper'] and b['lower'] <= a['upper']
    for version in ('before', 'after'):
        path = R / 'runs' / f'{pair["name"]}.rot{int(pair["rotate"])}.{pair["model"]}.{version}.json'
        run = json.loads(path.read_text())
        assert run['validated'] and run['certificates_verified']
        assert run['limit'] == 60
        assert run['initial_lower'] <= run['lower'] <= run['upper']
        assert run['native_sha256'] == digest(R / 'engines' / version / 'native_bounds.cpp')
        assert run['input_sha256'] == digest(R / 'inputs' / (pair['name'] + '.3kp'))
        assert run['branches'] == sum(x['branches'] for x in run['cp_calls'])
        assert all(x['workers'] == 1 and x['seed'] == 0 for x in run['cp_calls'])
        key = (pair['name'], pair['rotate'])
        cases.setdefault(key, []).append(run)
        count += 1
for key, runs in cases.items():
    assert len(runs) == 4
    assert len({r['initial_hash'] for r in runs}) == 1, key
    assert max(r['lower'] for r in runs) <= min(r['upper'] for r in runs), key
assert json.loads((R / 'results/preflight_summary.json').read_text())['passed'] == 32
audit = dict(runs=count, paired_comparisons=len(pairs), cases=len(cases), preflight_checks=32,
             source_and_harness_hashes_verified=True, identical_initial_packings_across_models=True,
             all_packings_and_certificates_verified=True, all_intervals_cross_consistent=True,
             all_solver_calls_single_worker_seed_zero=True)
(R / 'results/verification.json').write_text(json.dumps(audit, indent=2) + '\n')
print(json.dumps(audit, indent=2))
