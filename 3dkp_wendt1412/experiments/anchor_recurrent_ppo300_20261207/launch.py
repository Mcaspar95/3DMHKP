"""Start the frozen benchmark independently of SSH, retaining overlap provenance."""
import json, os, subprocess, sys, time
from pathlib import Path
from controller_utils import save
R = Path(__file__).resolve().parent
assert json.loads((R/'preflight/passed.json').read_text())['status']=='passed'
assert json.loads((R/'pipeline_smoke/status.json').read_text())['status']=='complete'
assert not (R/'suite').exists()
quarter = Path('/home/wendt/Projects/anchor_reheat_quarter_20261207')
active = []
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        args = path.read_bytes().replace(b'\0',b' ').decode()
        if str(quarter/'anchor_sa') in args and '--output' in args:
            pid = int(path.parent.name)
            active.append(dict(pid=pid,affinity=sorted(os.sched_getaffinity(pid)),command=args))
    except (OSError,ValueError,UnicodeError):
        pass
overlap = dict(recorded_unix=time.time(),quarter_reheat_workers=active,
    ppo_worker_cores=[0,1,9,15,16,17,18,23],ppo_controller_core=22,
    note='Shared host/cache/memory bandwidth. Distinct physical worker cores. Quarter solver/config unchanged.')
save(R/'overlap_quarter_manifest.json',overlap)
if active:
    save(quarter/'suite/overlap_recurrent_ppo300_manifest.json',overlap)
env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
with (R/'coordinator.log').open('w') as log:
    process = subprocess.Popen(['taskset','-c','22',sys.executable,str(R/'run.py')],
        cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
save(R/'launch.json',dict(pid=process.pid,started_unix=time.time(),
    approximate_duration_hours=7,command='taskset -c 22 .venv/bin/python run.py'))
print((R/'launch.json').read_text())
