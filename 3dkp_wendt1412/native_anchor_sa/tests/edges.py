"""Line-by-line agreement on boundary cases for all cache and mask sizes."""
from pathlib import Path
import tempfile
import subprocess
import random
import json

root = Path(__file__).resolve().parents[1]
rng = random.Random(231231)
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    exe = folder / 'verify'
    subprocess.run(['cc','-O2','-std=c99','-DANCHOR_VERIFY','-fsanitize=address,undefined',
                    '-fno-sanitize-recover=all',root/'src/anchor_sa.c','-lm','-o',exe],check=True)
    for k,n in enumerate((1,2,7,8,9,16,20,21,22,31,32,33,40,60,63,64,65,66,100,127,128,60,60,129,130,191,192,193,199,200)):
        size = (32767 if k == 21 else 40000 if k == 22 else 100)
        path = folder / 'instance.txt'
        lines = [f'{n} {size} {size} {size}']
        for i in range(n):
            edge = [rng.randint(1, max(2,size//7)) for _ in range(3)]
            if i==0: edge=[size+1]*3
            if i==1: edge=[1]*3
            if i==2: edge=[size,1,1]
            lines.append(' '.join(map(str,[i+1,*edge,rng.randrange(100)])))
        path.write_text('\n'.join(lines)+'\n')
        for rot in (True,False):
            out = folder / f'{k}_{rot}'
            subprocess.run([exe,'--seed',str(k+1),'--input',path,'--output',out,
                            '--iterations','2500','--cooling-rate','.997',
                            *([] if rot else ['--no-rotations'])],check=True,stdout=subprocess.DEVNULL)
            assert json.loads((out/'result.json').read_text())['packing_audit']
    print('Boundary cases passed')
