"""Fixed-work comparison of the standalone and GUI native AnchorSA engines.

Run from a checkout containing c2fec00, or supply an extracted baseline tree.
Only the standard library, Git and a C99 compiler are needed.
"""
import argparse
import csv
import ctypes as ct
from itertools import permutations
import json
import math
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = 'c2fec009cdf2fbdc069a2221e4d0ebd7189dcede'
WORK = {20: 120000, 60: 80000, 64: 80000, 65: 32000, 128: 20000,
        129: 16000, 256: 8000, 512: 4000, 1024: 1800}
X86 = platform.machine().lower() in ('x86_64', 'amd64')


def extract_baseline(dest):
    files = ['native_anchor_core.c', 'native_anchor_repair.h']
    files += ['native_anchor_sa/src/'+name for name in
              ('anchor_sa.c', 'exchange.h', 'incremental.h', 'projections.h',
               'repair_core.h', 'schedule.h')]
    for name in files:
        path = dest/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(['git', 'show', BASE+':'+name], cwd=ROOT))
    return dest


def build(root, out, variant):
    flags = ['cc', '-O3', '-std=c99', '-ffp-contract=off']
    if variant == 'avx2':
        flags.append('-DANCHOR_AVX2_ONLY')
    elif X86:
        flags.append('-march=native')
    if variant == 'scalar':
        flags.append('-DANCHOR_SCALAR')
    exe = out/variant
    lib = out/(variant+'.so')
    subprocess.run([*flags, root/'native_anchor_sa/src/anchor_sa.c', '-lm', '-o', exe], check=True)
    subprocess.run([*flags, '-shared', '-fPIC', root/'native_anchor_core.c', '-lm', '-o', lib], check=True)
    return exe, ct.CDLL(str(lib))


def instance(n):
    if n == 20:
        lines = (ROOT/'native_anchor_sa/inputs/ep3-20-L-C-90.txt').read_text().splitlines()
        return list(map(int, lines[0].split()[1:])), [list(map(int, r.split()[1:])) for r in lines[1:]]
    src = ROOT/'instances/Pisinger_Egeblad_09/ep3-60-U-R-90.3kp'
    with src.open() as f:
        rows = list(csv.reader(f))
    cap = [round(int(v)*(n/60)**(1/3)) for v in rows[0][1:]]
    items = [list(map(int, row[2:6])) for row in rows if row and row[0]=='box']
    assert len(items) == 60
    return cap, [items[i%60] for i in range(n)]


def cli(exe, path, seed, steps, cooling, out):
    subprocess.run([exe, '--input', path, '--seed', str(seed), '--output', out,
                    '--iterations', str(steps), '--cooling-rate', str(cooling)],
                   check=True, stdout=subprocess.DEVNULL)
    r = json.loads((out/'result.json').read_text())
    assert r['steps'] == steps and r['packing_audit']
    signature = {key: r[key] for key in ('revenue', 'current_revenue', 'accepted', 'best_state',
                                          'current_state', 'packing', 'rng_hash', 'move_counts')}
    return r['elapsed_seconds'], r.get('projection', 'baseline'), signature


def gui(lib, cap, items, seed, steps, cooling, ref, expected, planar=False):
    # Measure just the GUI C engine. Initialization and both snapshots are outside the timer.
    n = len(items)
    def ints(values):
        return (ct.c_int*len(values))(*values)
    choices = [list(dict.fromkeys(permutations(row[:3]))) for row in items]
    if planar:
        choices = [[d for d in opts if d[2] == 1] for opts in choices]
    dims = [x for opts in choices for d in opts+[(0,0,0)]*(6-len(opts)) for x in d]
    profits = [row[3] for row in items]
    lib.na_create.restype = ct.c_void_p
    ptr = ct.c_void_p(lib.na_create(n, ints(cap), ints(list(map(len,choices))),
                                   ints(dims), (ct.c_int64*n)(*profits), ct.c_uint64(seed)))
    assert ptr.value
    try:
        if expected != 'baseline':
            lib.na_projection.restype = ct.c_char_p
            assert lib.na_projection(ptr).decode() == expected
        temp, rate = ct.c_double(max(1., .05*sum(profits))), ct.c_double(cooling)
        lib.na_advance.restype = ct.c_double
        start = time.perf_counter()
        lib.na_advance(ptr, steps, temp, rate)
        elapsed = time.perf_counter()-start
        for best in (0, 1):
            boxes = ((ct.c_int*7)*n)()
            assignment, order = (ct.c_int*n)(), (ct.c_int*n)()
            stats = (ct.c_uint64*2)()
            count = lib.na_snapshot(ptr, best, boxes, assignment, order, stats)
            assert 0 <= count <= n and list(stats) == [steps, ref['accepted']]
            state = ref['best_state' if best else 'current_state']
            assert list(assignment) == state['assignment'] and list(order) == state['order']
            assert sum(profits[b[0]] for b in boxes[:count]) == ref['revenue' if best else 'current_revenue']
            if best:
                assert [dict(customer=b[0]+1, position=b[1:4], dims=b[4:7])
                        for b in boxes[:count]] == ref['packing']
        return elapsed
    finally:
        lib.na_free.restype = None
        lib.na_free(ptr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, help='extracted c2fec00 directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--avx2', action='store_true', help='also run an AVX2-only build on AVX2 hosts')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--sizes', type=int, nargs='+', choices=WORK, default=list(WORK))
    args = parser.parse_args()
    if not __debug__ or args.seeds < 1:
        parser.error('Assertions must be enabled and at least one seed is required')
    rng = random.Random(436)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        old = args.baseline or extract_baseline(folder/'original')
        builds = {v: build(old if v=='old' else ROOT, folder, v)
                  for v in ['old','new','scalar'] + (['avx2'] if args.avx2 else [])}
        with args.output.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['boxes','seed','variant','projection','steps','cli_seconds',
                             'gui_core_seconds','best_revenue','accepted','rng_hash'])
            for n in args.sizes:
                cap, items = instance(n)
                path = folder/'instance.txt'
                lines = [[n,*cap]] + [[i,*row] for i,row in enumerate(items,1)]
                path.write_text(''.join(' '.join(map(str,line))+'\n' for line in lines))
                steps = WORK[n]
                cooling = math.exp(-10/steps)
                variants = [v for v in builds if v!='old' or n<=128]
                rates = {v: [] for v in variants}
                for seed in range(1,args.seeds+1):
                    rng.shuffle(variants)
                    ref = None
                    for v in variants:
                        exe, lib = builds[v]
                        wall, kernel, sig = cli(exe, path, seed, steps, cooling, folder/f'{n}-{seed}-{v}')
                        if v == 'avx2':
                            assert kernel == 'avx2'
                        if ref is None:
                            ref = sig
                        assert sig == ref, (v, n, seed, [key for key in sig if sig[key]!=ref[key]])
                        gui_time = gui(lib, cap, items, seed, steps, cooling, ref, kernel)
                        writer.writerow([n,seed,v,kernel,steps,wall,gui_time,sig['revenue'],
                                         sig['accepted'],sig['rng_hash']])
                        rates[v].append(steps/wall)
                f.flush()
                print(n, {v: round(median(values)) for v,values in rates.items()}, flush=True)


if __name__ == '__main__':
    main()
