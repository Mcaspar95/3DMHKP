import subprocess,concurrent.futures,sys,time
from pathlib import Path
p=Path(__file__).resolve().parent
while not (p/'COMPLETE').exists():time.sleep(5)
def run(g):
 with (p/f'fixed_{g}.log').open('w') as f:subprocess.run([sys.executable,str(p/'fixed_reference.py'),str(g)],stdout=f,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,range(5)))
(p/'FIXED_COMPLETE').write_text('complete')
