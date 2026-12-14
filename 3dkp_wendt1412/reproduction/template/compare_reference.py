"""Compare newly completed runs against the archived December 8 results."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent


def main():
    rows = []
    for path in sorted((ROOT / 'benchmark_reference/runs').glob('*.json')):
        current = ROOT / 'runs' / path.name
        if not current.exists():
            continue
        old, new = json.loads(path.read_text()), json.loads(current.read_text())
        if old['input_sha256'] != new['input_sha256'] or old['limit'] != new['limit']:
            raise RuntimeError('Input or time budget mismatch: ' + path.name)
        row = {k: new[k] for k in ('name', 'model', 'rotations')}
        for key in ('lower_bound', 'upper_bound', 'gap_percent', 'wall_seconds', 'branches'):
            row['reference_' + key] = old[key]
            row['new_' + key] = new[key]
            row['delta_' + key] = new[key] - old[key]
        row['same_initial_packing'] = old['initial_hash'] == new['initial_hash']
        row['reference_optimal'] = old['lower_bound'] == old['upper_bound']
        row['new_optimal'] = new['lower_bound'] == new['upper_bound']
        rows.append(row)
    if not rows:
        raise SystemExit('No new runs found in runs/. Run reproduce.py full first.')
    with (ROOT / 'comparison_dec08.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Compared {len(rows)}/240 runs in comparison_dec08.csv; deltas are new minus reference.')


if __name__ == '__main__':
    main()
