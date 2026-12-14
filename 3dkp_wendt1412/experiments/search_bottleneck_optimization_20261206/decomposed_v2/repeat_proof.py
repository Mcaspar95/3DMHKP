"""Repeat the nontrivial solved case after the main serial panel completes."""
from pathlib import Path
import json
import statistics
import subprocess
import sys

R = Path(__file__).resolve().parent
assert json.loads((R / 'results/RUNNING.json').read_text())['state'] == 'complete'
folder = R / 'proof_repeats'
folder.mkdir(exist_ok=True)
runs = {'before': [], 'after': []}
for repeat in range(5):
    for version in (['before', 'after'] if repeat % 2 == 0 else ['after', 'before']):
        path = folder / f'{repeat}.{version}.json'
        with path.with_suffix('.log').open('w') as log:
            subprocess.run([sys.executable, str(R / 'worker.py'), 'decomposed', version,
                            'ep3-60-F-C-50', '0', '--seconds', '60', '--output', str(path)],
                           check=True, stdout=log, stderr=subprocess.STDOUT, timeout=120)
        run = json.loads(path.read_text())
        assert run['status'] == 'OPTIMAL' and run['lower'] == run['upper'] == 467730
        assert run['validated'] and run['certificates_verified']
        runs[version].append(run)
        print(repeat, version, run['wall_seconds'], run['branches'], flush=True)
assert len({r['initial_hash'] for values in runs.values() for r in values}) == 1
summary = {v: dict(seconds=[r['wall_seconds'] for r in values],
                   median_seconds=statistics.median(r['wall_seconds'] for r in values),
                   min_seconds=min(r['wall_seconds'] for r in values),
                   max_seconds=max(r['wall_seconds'] for r in values),
                   branches=[r['branches'] for r in values]) for v, values in runs.items()}
summary['ratio_of_medians'] = summary['before']['median_seconds'] / summary['after']['median_seconds']
summary['scope'] = 'Five additional serial repeats of the solved fixed 60-item decomposed case; same seed, limits, and adapter. Selected after observing the main panel; this is a timing stability check, not an independent instance sample.'
(R / 'results/proof_repeats.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
