"""Audit saved benchmark states, including an independent graph relaxation decoder."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random

from critical_triple_sa import ranks_of, relation
from instance_io import load_instance
from metaheuristics import Decoder


def relax(n, dims, edges):
    pos = [[0, 0, 0] for _ in range(n)]
    for iteration in range(n + 1):
        changed = False
        for u, v, a in edges:
            end = pos[u][a] + dims[u][a]
            if end > pos[v][a]:
                pos[v][a] = end
                changed = True
        if not changed:
            return pos
    raise AssertionError('Positive axis cycle')


def audit(root):
    data = json.loads((root / 'results.json').read_text())
    for name, digest in data['metadata']['source_hashes'].items():
        assert hashlib.sha256((root / 'source_snapshot' / name).read_bytes()).hexdigest() == digest
    for name, digest in data['metadata']['input_hashes'].items():
        assert hashlib.sha256((root / (name + '.json')).read_bytes()).hexdigest() == digest
    starts = {}
    seen = set()
    for row in data['results']:
        key = (row['instance'], row['seed'], row['variant'])
        assert key not in seen
        seen.add(key)
        starts.setdefault(key[:2], set()).add(row['initial_objective'])
        inst = load_instance(root / (row['instance'] + '.json'), m=1, gamma=0)
        dec = Decoder(inst, allow_rotations=False)
        ids, container = dec.customers, inst['vehicles'][1]
        n = len(ids)
        if row['variant'] == 'triple80':
            _, dims, pos = dec._sequence_triple_state(ids, container, tuple(tuple(s) for s in row['genome']))
        else:
            dims = {i: tuple(inst['items'][ids[i]]) for i in range(n)}
            edges = row['edges']
            assert len(edges) == n * (n - 1) // 2
            assert {tuple(sorted((u, v))) for u, v, a in edges} == set(combinations(range(n), 2))
            assert all(a in (0, 1, 2) for _, _, a in edges)
            pos = relax(n, dims, edges)
            assert pos == row['positions']
            rng = random.Random(row['seed'])
            seq = []
            for _ in range(3):
                order = list(range(n)); rng.shuffle(order); seq.append(order)
            ranks = ranks_of(seq)
            changes = sum(relation(ranks, u, v)[2] != a for u, v, a in edges)
            assert changes == row['best_axis_changes']
            if row['variant'] == 'direct80':
                assert changes == row['transfer_proposals'] == row['accepted_transfers'] == 0
            assert row['accepted_transfers'] <= row['transfer_proposals'] <= row['steps']
            assert row['transfer_cycle_rejections'] <= row['cycle_rejections']
        inside = [i for i in range(n) if all(0 <= pos[i][a] and pos[i][a] + dims[i][a] <= container[a] for a in range(3))]
        assert sum(inst['revenues'][ids[i]] for i in inside) == row['objective']
        for i, j in combinations(range(n), 2):
            assert any(pos[i][a] + dims[i][a] <= pos[j][a] or pos[j][a] + dims[j][a] <= pos[i][a] for a in range(3))
        saved = {p['customer']: p for p in row['packing']}
        assert len(saved) == len(row['packing']) == row['served']
        assert set(saved) == {ids[i] for i in inside}
        for i in inside:
            assert list(pos[i]) == saved[ids[i]]['position']
            assert list(dims[i]) == saved[ids[i]]['dimensions']
    assert all(len(values) == 1 for values in starts.values())
    variants = data['metadata'].get('variants', ['triple80', 'direct80', 'transfer80'])
    assert len(seen) == len(variants) * len(data['metadata']['input_hashes']) * data['metadata']['seeds']
    assert seen == {(name, seed, variant) for name, seed in starts for variant in variants}
    result = dict(status='passed', runs=len(seen), checks=['source/input hashes', 'matched starts',
        'state reconstruction via independent relaxation', 'full-layout nonoverlap',
        'inside subset and profit', 'saved packing coordinates', 'one separation per pair', 'axis-change counters'])
    (root / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(root, json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    for root in parser.parse_args().directories:
        audit(root)
