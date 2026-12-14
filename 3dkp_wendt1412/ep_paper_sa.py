"""Validated runner for the EP paper reconstruction (fixed-orientation 3DKP)."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from instance_io import load_instance
from metaheuristics import Placement, Solution, validate_solution

ROOT = Path(__file__).resolve().parent
INSTANCE = ROOT / 'instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'


def encode(instance):
    if instance['m'] != 1 or instance.get('gamma', 0) != 0 or instance.get('weight_capacity') is not None:
        raise ValueError('Single-bin pure geometric knapsack required')
    ids = sorted(instance['items'])
    if any(int(instance['revenues'][i]) != instance['revenues'][i] for i in ids):
        raise ValueError('Integer profits required')
    return '\n'.join([' '.join(map(str, [len(ids), *instance['vehicles'][1]]))] +
                     [' '.join(map(str, [*instance['items'][i], int(instance['revenues'][i])])) for i in ids]) + '\n'


def reference_decode(instance, genome, shaded=True):
    """Independent literal implementation of Section 5.2 including shading."""
    ids = sorted(instance['items'])
    dims = [instance['items'][i] for i in ids]
    ranks = [{i: q for q, i in enumerate(s)} for s in genome]
    positions, active = [None] * len(ids), []
    for i in genome[1]:
        pos = [0, 0, 0]
        for j in active:
            a, c = ranks[0][j] < ranks[0][i], ranks[2][j] < ranks[2][i]
            axis = 0 if a and not c else 1 if c and not a else 2
            pos[axis] = max(pos[axis], positions[j][axis] + dims[j][axis])
        positions[i] = pos
        if shaded:
            active = [j for j in active if not (
                positions[j][0] + dims[j][0] <= pos[0] + dims[i][0] and
                positions[j][1] + dims[j][1] <= pos[1] + dims[i][1] and
                positions[j][2] + dims[j][2] < pos[2] + dims[i][2])]
        active.append(i)
    return positions


def validate_record(instance, record, shaded):
    ids = sorted(instance['items'])
    genome = record['genome']
    assert len(genome) == 3 and all(sorted(s) == list(range(len(ids))) for s in genome)
    assert record['positions'] == reference_decode(instance, genome, shaded)
    inside = [i for i in genome[1] if all(record['positions'][i][a] + instance['items'][ids[i]][a]
                                         <= instance['vehicles'][1][a] for a in range(3))]
    assert record['inside'] == inside
    placements = [Placement(ids[i], tuple(record['positions'][i]), instance['items'][ids[i]]) for i in inside]
    served = [p.customer for p in placements]
    solution = Solution(record['objective'], record['objective'], 0,
                        {1: [0] + served + ([0] if served else [])}, {1: placements}, sorted(served),
                        (1,) * len(ids), tuple(genome[1]))
    validate_solution({**instance, 'allow_rotations': False}, solution)
    assert record['accepted'] <= record['steps']
    assert record['accepted_worse'] + record['accepted_equal'] <= record['accepted']
    return solution


def verify_source(instance, path):
    boxes = []
    with path.open() as f:
        for row in csv.reader(f, skipinitialspace=True):
            if not row:
                continue
            if row[0] == 'dim':
                assert tuple(map(int, row[1:])) == instance['vehicles'][1]
            elif row[0] == 'box':
                _, w, h, d, profit, copies = map(int, row[1:])
                boxes.extend([((w, h, d), profit)] * copies)
    assert boxes == [(instance['items'][i], instance['revenues'][i]) for i in sorted(instance['items'])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=600)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--mask-classes', type=int, choices=[5, 7], default=7)
    parser.add_argument('--unshaded', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.seeds < 1 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('Positive seeds and finite positive seconds required')
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    binary = output.parent / ('ep_paper_sa_' + output.stem)
    subprocess.run(['c++', '-std=c++17', '-O3', '-Wall', '-Wextra', str(ROOT/'ep_paper_sa.cpp'), '-o', str(binary)], check=True)
    instance = load_instance(INSTANCE, m=1, gamma=0)
    verify_source(instance, INSTANCE.with_suffix('.3kp'))
    payload = encode(instance)
    relaxation = json.loads(subprocess.check_output([str(binary), 'relax'], input=payload, text=True))
    # Match both published checks, rather than borrowing n1 from the wrong dataset.
    assert relaxation == dict(upper_bound=604852, n1=55), relaxation
    rows = []
    metadata = dict(instance=INSTANCE.name, seconds_per_seed=args.seconds, seeds=args.seeds,
                    shaded=not args.unshaded, mask_classes=args.mask_classes, relaxation=relaxation,
                    t0=605, ts=3025, paper_best=550375,
                    source_sha256=hashlib.sha256((ROOT/'ep_paper_sa.cpp').read_bytes()).hexdigest(),
                    input_sha256=hashlib.sha256(INSTANCE.read_bytes()).hexdigest(),
                    assumptions=['profit-normalized loss (maximization interpretation of Fig. 4)',
                                 'uniform random initial permutations; mt19937_64',
                                 'uniform masks' if args.mask_classes==7 else 'uniform five move classes'])
    status_path = output.with_suffix('.status.json')
    try:
        for seed in range(1, args.seeds+1):
            status_path.write_text(json.dumps(dict(status='running', completed=len(rows), total=args.seeds,
                current_seed=seed, run_started_utc=datetime.now(timezone.utc).isoformat()), indent=2)+'\n')
            result = json.loads(subprocess.check_output([str(binary), 'search', str(args.seconds), str(seed),
                '55', str(args.mask_classes), str(int(not args.unshaded)), '0'], input=payload, text=True))
            validate_record(instance, result, not args.unshaded)
            result['seed'] = seed
            rows.append(result)
            temporary = output.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(metadata=metadata, results=rows), indent=2)+'\n')
            temporary.replace(output)
            print(json.dumps({k:v for k,v in result.items() if k not in ('genome','positions','inside','history')}), flush=True)
        values = [r['objective'] for r in rows]
        report = f'''# EP-60 paper reconstruction\n\n{args.seeds} seeds, {args.seconds:g} seconds per seed; shading: {not args.unshaded}; {args.mask_classes} move classes/masks.\n\nBest: {max(values):,}; mean: {statistics.mean(values):,.1f}; worst: {min(values):,}.\nPaper best: 550,375. Best gap: {100*(550375-max(values))/550375:.2f}%.\n\nAll packings independently decoded and validated. This is a documented reconstruction with unresolved paper ambiguities, not original author code.\n'''
        output.with_suffix('.md').write_text(report)
        status_path.write_text(json.dumps(dict(status='complete',completed=len(rows),total=args.seeds,
            finished_utc=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
    except BaseException as exc:
        status_path.write_text(json.dumps(dict(status='failed',completed=len(rows),total=args.seeds,error=str(exc)),indent=2)+'\n')
        raise


if __name__ == '__main__':
    main()
