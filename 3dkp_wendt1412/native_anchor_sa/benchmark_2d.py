"""Measure both native engines against the original and a move-matched 3D build."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import tempfile

if __package__:
    from .benchmark import ROOT, build, cli, gui
else:
    from benchmark import ROOT, build, cli, gui

BASE = 'c8aa132939777c6903c0e528c22d9bb168cd366c'
WORK = {60: 75000, 128: 40000, 256: 18000, 512: 6000, 1024: 1800}


def baseline(folder):
    for name in ('native_anchor_core.c', 'native_anchor_sa/src/anchor_sa.c',
                 *('native_anchor_sa/src/'+h+'.h' for h in
                   ('state', 'repair_core', 'exchange', 'incremental', 'projections', 'schedule'))):
        path = folder/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(['git', 'show', BASE+':'+name], cwd=ROOT))
    return folder


def match_moves(original, dest):
    """Leave the 3D decoder untouched. Zero-initialized z stays zero."""
    src = dest/'native_anchor_sa/src'
    shutil.copytree(original/'native_anchor_sa/src', src)
    shutil.copyfile(original/'native_anchor_core.c', dest/'native_anchor_core.c')
    for name, old, new in [
        ('state.h', 'a<3;a++)s->anchor', 'a<2;a++)s->anchor'),
        ('state.h', 'int a=(int)below(r,3);', 'int a=(int)below(r,2);'),
        ('anchor_sa.c', 'int v[3]={d[perm[k][0]]', 'if(perm[k][2]!=2)continue;\n   int v[3]={d[perm[k][0]]'),
    ]:
        path = src/name
        code = path.read_text()
        assert code.count(old) == 1, (name, old)
        path.write_text(code.replace(old, new))
    return dest


def rectangles(n, seed):
    rng = random.Random(437+n*128+seed)
    rect = [(rng.randint(8, 80), rng.randint(8, 80)) for _ in range(n)]
    width = round(math.sqrt(sum(w*h for w, h in rect)*.75))
    return [width, width, 1], [[w, h, 1, round(w*h*rng.uniform(.8, 1.2))] for w, h in rect]


def write_instance(folder, n, seed):
    cap, items = rectangles(n, seed)
    path = folder/'instance.txt'
    lines = [[n,*cap]] + [[i,*row] for i,row in enumerate(items,1)]
    path.write_text(''.join(' '.join(map(str,line))+'\n' for line in lines))
    return cap, items, path


def timed_compare(args, old, folder, writer):
    """Use the unmodified timed CLI and the production default schedule."""
    builds = {tag: build(src, folder, tag)[0] for tag, src in [('original_cli', old), ('2d', ROOT)]}
    writer.writerow(['items','seed','variant','projection','budget','steps','cli_seconds',
                     'best_revenue','packed'])
    for n in args.sizes:
        for seed in range(1, args.seeds+1):
            _, _, path = write_instance(folder, n, seed)
            for tag in (list(builds) if seed%2 else reversed(builds)):
                out = folder/f'{n}-{seed}-{tag}'
                subprocess.run([builds[tag], '--input', path, '--seed', str(seed), '--output', out,
                                '--seconds', str(args.seconds)], check=True, stdout=subprocess.DEVNULL)
                r = json.loads((out/'result.json').read_text())
                assert r['packing_audit'] and r['budget_seconds'] == args.seconds
                writer.writerow([n,seed,tag,r['projection'],args.seconds,r['steps'],
                                 r['elapsed_seconds'],r['revenue'],len(r['packing'])])
        fcount = args.seeds*len(builds)
        print(n, fcount, 'timed runs verified', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, help='extracted c8aa132 tree')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--avx2', action='store_true', help='also compare AVX2-only builds')
    parser.add_argument('--seconds', type=float, help='instead compare equal-time standalone runs')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--sizes', type=int, nargs='+', choices=WORK, default=list(WORK))
    args = parser.parse_args()
    if not __debug__ or min(args.seeds, args.repeats) < 1:
        parser.error('Enable assertions and supply positive seed and repetition counts')
    with tempfile.TemporaryDirectory() as tmp, args.output.open('w', newline='') as f:
        folder = Path(tmp)
        old = args.baseline or baseline(folder/'original')
        writer = csv.writer(f, lineterminator='\n')
        if args.seconds is not None:
            if not math.isfinite(args.seconds) or args.seconds <= 0:
                parser.error('Time budget must be positive and finite')
            return timed_compare(args, old, folder, writer)
        matched = match_moves(old, folder/'controlled')
        sources = {'original': old, 'matched': matched, '2d': ROOT}
        if args.avx2:
            sources.update(matched_avx2=matched, planar_avx2=ROOT)
        builds = {}
        for tag, src in sources.items():
            dest = folder/('build-'+tag)
            dest.mkdir()
            builds[tag] = build(src, dest, 'avx2' if tag.endswith('_avx2') else 'native')
        writer.writerow(['items','seed','repeat','variant','projection','steps','cli_seconds',
                         'gui_core_seconds','best_revenue','packed','accepted','rng_hash'])
        for n in args.sizes:
            steps = WORK[n]
            cooling = math.exp(-10/steps)
            ratios = {tag: [] for tag in builds if tag in ('2d','planar_avx2')}
            for seed in range(1, args.seeds+1):
                cap, items, path = write_instance(folder, n, seed)
                refs = {}
                times = {tag: [] for tag in builds}
                order = list(builds)
                random.Random(n*100+seed).shuffle(order)
                for rep in range(args.repeats):
                    order = order[1:]+order[:1]
                    for tag in order:
                        exe, lib = builds[tag]
                        out = folder/f'{n}-{seed}-{tag}-{rep}'
                        wall, kernel, sig = cli(exe, path, seed, steps, cooling, out)
                        if tag.endswith('_avx2'):
                            assert kernel == 'avx2'
                        # The original has a different search space and RNG stream.
                        ref = refs.setdefault(tag == 'original', sig)
                        assert sig == ref, (tag, n, seed, [key for key in sig if sig[key]!=ref[key]])
                        core = gui(lib, cap, items, seed, steps, cooling, ref, kernel,
                                   planar=tag.startswith('matched'))
                        writer.writerow([n,seed,rep+1,tag,kernel,steps,wall,core,sig['revenue'],
                                         len(sig['packing']),sig['accepted'],sig['rng_hash']])
                        times[tag].append((wall, core))
                for tag in ratios:
                    base = 'matched' if tag == '2d' else 'matched_avx2'
                    ratios[tag].append([median(a)/median(b) for a,b in
                                        zip(zip(*times[base]), zip(*times[tag]))])
            f.flush()
            print(n, 'CLI and GUI core speedups over matched 3D',
                  {tag: [round(median(v),3) for v in zip(*values)]
                   for tag,values in ratios.items()}, flush=True)


if __name__ == '__main__':
    main()
