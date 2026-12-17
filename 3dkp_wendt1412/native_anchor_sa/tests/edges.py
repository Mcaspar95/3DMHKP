"""Cross-check every changed proposal against the independent full decoder."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--avx2', action='store_true', help='disable AVX-512 and require AVX2')
parser.add_argument('--expect', choices=['neon', 'avx512bw', 'scalar'])
args = parser.parse_args()
rng = random.Random(231231)
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    exe = folder / 'verify'
    flags = ['-O2', '-std=c99', '-DANCHOR_VERIFY', '-fsanitize=address,undefined',
             '-fno-sanitize-recover=all']
    if args.avx2:
        flags.append('-DANCHOR_AVX2_ONLY')
    if args.expect == 'scalar':
        flags.append('-DANCHOR_SCALAR')
    subprocess.run(['cc', *flags, root/'src/anchor_sa.c', '-lm', '-o', exe], check=True)
    subprocess.run(['cc', *flags, root/'tests/dense.c', '-lm', '-o', folder/'dense'], check=True)
    subprocess.run([folder/'dense'], check=True)
    sizes = (1, 2, 7, 8, 9, 15, 16, 17, 20, 21, 22, 31, 32, 33, 40, 60, 63, 64, 65,
             66, 100, 127, 128, 129, 159, 160, 161, 255, 256, 257, 511, 512, 513,
             1023, 1024)
    cases = [(n, 100) for n in sizes] + [(129, 32767), (129, 32768), (60, 40000)]
    tests = [(n, size, axes) for axes in (3, 2) for n, size in cases]
    for k, (n, size, axes) in enumerate(tests):
        path = folder / 'instance.txt'
        lines = [' '.join(map(str, [n]+[size]*axes))]
        for i in range(n):
            edge = [rng.randint(1, max(2, size//7)) for _ in range(3)]
            if i == 0:
                edge = [size+1]*3 if size != 32767 else [size]*3
            if i == 1:
                edge = [1]*3
            if i == 2:
                edge = [size, 1, 1]
            lines.append(' '.join(map(str, [i+1, *edge[:axes], rng.randrange(100)])))
        path.write_text('\n'.join(lines)+'\n')
        for rot in (True, False):
            out = folder / f'{k}_{rot}'
            # Bound the runtime of the quadratic reference on large inputs.
            steps = min(2500, max(20, 14000000//(n*n)))
            subprocess.run([exe, '--seed', str(k+1), '--input', path, '--output', out,
                            '--iterations', str(steps), '--cooling-rate', '.997',
                            *([] if rot else ['--no-rotations'])], check=True, stdout=subprocess.DEVNULL)
            result = json.loads((out/'result.json').read_text())
            assert result['packing_audit']
            assert result['dimensions'] == axes
            if axes == 2:
                for key in ('current_state', 'best_state'):
                    assert all(p[2] == 0 for p in result[key]['anchors'])
                    assert all(o in ((0, 1) if rot else (0,)) for o in result[key]['orientations'])
                assert all(b['position'][2] == 0 and b['dims'][2] == 1 for b in result['packing'])
            expected = 'avx2' if args.avx2 else args.expect
            if size > 32767:
                expected = 'scalar'
            if expected:
                assert result['projection'] == expected, (n, size, result['projection'])
    # A thin container can still require an out-of-plane rotation.
    examples = [('compact', '1 8 5\n17 5 8 42\n', 2),
                ('padded', '1 8 5 1\n17 5 8 1 42\n', 2),
                ('deep', '1 8 5 1\n17 1 8 5 42\n', 3)]
    for name, content, axes in examples:
        path.write_text(content)
        out = folder/name
        subprocess.run([exe, '--input', path, '--output', out, '--iterations', '500'],
                       check=True, stdout=subprocess.DEVNULL)
        result = json.loads((out/'result.json').read_text())
        assert result['dimensions'] == axes and result['revenue'] == 42
        assert result['packing'] == [dict(customer=17, position=[0, 0, 0], dims=[8, 5, 1])]
        if name == 'compact':
            reference = result
        if name == 'padded':
            for key in ('current_state', 'best_state', 'rng_hash', 'accepted'):
                assert result[key] == reference[key]
    for n in (0, 1025):
        path.write_text(f'{n} 100 100 100\n')
        run = subprocess.run([exe, '--input', path, '--output', folder/'bad',
                              '--iterations', '1'], capture_output=True)
        assert run.returncode and b'1024' in run.stderr
        assert not (folder/'bad').exists()
    print(f'{2*len(tests)} boundary cases, dense prefixes and size validation passed')
