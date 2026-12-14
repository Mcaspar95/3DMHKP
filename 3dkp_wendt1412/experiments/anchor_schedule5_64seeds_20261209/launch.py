import os,subprocess,sys,time,json
from pathlib import Path
R=Path(__file__).resolve().parent
assert not (R/'suite').exists()
with (R/'coordinator.log').open('w') as log:
    p=subprocess.Popen(['taskset','-c','22',sys.executable,str(R/'driver.py')],cwd=R,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
record=dict(pid=p.pid,started_unix=time.time(),estimated_seconds=700)
(R/'launch.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
