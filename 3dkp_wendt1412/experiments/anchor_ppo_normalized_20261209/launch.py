import json,os,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent
assert json.loads((R/'preflight/passed.json').read_text())['status']=='passed'
assert json.loads((R/'pipeline_smoke/status.json').read_text())['status']=='complete'
assert not (R/'suite').exists()
with (R/'coordinator.log').open('w') as log:
    p=subprocess.Popen(['taskset','-c','22',sys.executable,str(R/'run.py')],cwd=R,
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record=dict(pid=p.pid,started_unix=time.time(),expected_seconds=26400)
(R/'launch.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
