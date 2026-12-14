"""Paired, equal-budget experiment for critical-path-guided sequence swaps."""
import argparse
import hashlib
import json
import platform
import statistics
from datetime import datetime, timezone
from pathlib import Path
from critical_triple_sa import critical_triple_sa
from instance_io import load_instance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=2)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=None, help='Use equal iteration budgets instead of wall time')
    parser.add_argument('--output', type=Path, default=Path('experiments/critical_triple/pilot.json'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    names = ['ep3-20-C-C-50', 'ep3-40-D-R-50', 'ep3-60-U-R-90']
    status_path = args.output.with_suffix('.status.json')
    total = len(names) * args.seeds * 2
    started = datetime.now(timezone.utc).isoformat()
    for name in names:
        instance = load_instance(Path('instances/Pisinger_Egeblad_09') / (name + '.json'), m=1, gamma=0)
        for seed in range(1, args.seeds + 1):
            # Alternate execution order to reduce systematic timing bias.
            variants = [('random', 0), ('critical80', 0.8)]
            if seed % 2 == 0:
                variants.reverse()
            for label, probability in variants:
                status_path.write_text(json.dumps(dict(status='running', started_utc=started,
                    completed=len(rows), total=total, current_instance=name,
                    current_seed=seed, current_variant=label,
                    run_started_utc=datetime.now(timezone.utc).isoformat()), indent=2) + '\n')
                solution, stats = critical_triple_sa(instance, seed=seed,
                    seconds=None if args.iterations else args.seconds,
                    iterations=args.iterations, guided_probability=probability)
                row = dict(instance=name, seed=seed, variant=label, objective=solution.objective,
                           served=len(solution.served), **stats)
                rows.append(row)
                print(json.dumps({k: v for k, v in row.items() if k != 'genome'}), flush=True)
                temporary = args.output.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(python=platform.python_version(),
                    budget_seconds=None if args.iterations else args.seconds,
                    budget_iterations=args.iterations, rotations=False,
                    source_sha256=hashlib.sha256(Path('critical_triple_sa.py').read_bytes()).hexdigest(),
                    results=rows), indent=2) + '\n')
                temporary.replace(args.output)
    report = ['# Critical-triple comparison', '',
              f'{args.seeds} seeds per variant; budget: {args.iterations} moves' if args.iterations else
              f'{args.seeds} seeds per variant; budget: {args.seconds:g} seconds per run',
              'Fixed orientations; all returned packings validated.', '',
              '| Instance | Random mean | Guided mean | Change | Guided wins/ties/losses |',
              '|---|---:|---:|---:|---:|']
    for name in names:
        a, b = [sorted([r for r in rows if r['instance'] == name and r['variant'] == v],
                       key=lambda r: r['seed']) for v in ('random', 'critical80')]
        av, bv = [statistics.mean(r['objective'] for r in group) for group in (a, b)]
        wins = sum(y['objective'] > x['objective'] for x, y in zip(a, b))
        ties = sum(y['objective'] == x['objective'] for x, y in zip(a, b))
        change = f'{100 * (bv / av - 1):+.2f}%' if av else 'n/a'
        report.append(f'| {name} | {av:,.1f} | {bv:,.1f} | {change} | {wins}/{ties}/{len(a)-wins-ties} |')
    args.output.with_suffix('.md').write_text('\n'.join(report) + '\n')
    status_path.write_text(json.dumps(dict(status='complete', started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(), completed=len(rows), total=total), indent=2) + '\n')


if __name__ == '__main__':
    main()
