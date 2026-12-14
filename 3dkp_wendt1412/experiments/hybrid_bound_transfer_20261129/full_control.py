"""Queue the missing full-enhanced positive control after the four-run batch."""
from datetime import datetime,timezone
import json
import os
import subprocess
import sys
import time
from run import HERE,ROOT,digest,write

if __name__=='__main__':
    if (HERE/'control_extension.json').exists():raise RuntimeError('Extension already scheduled')
    protocol=json.loads((HERE/'protocol.json').read_text())
    meta=dict(scheduled_utc=datetime.now(timezone.utc).isoformat(),name='ep3-20-F-C-50',variant='enhanced',
        seconds=3600,workers=1,seed=0,concurrent_instances=1,sources=protocol['sources'],
        runner_sha256=digest(HERE/'run.py'),reason='Complete the one-hour positive-control three-way comparison.',
        timing='Starts after the four-run batch; report matched search CPU checkpoints to expose scheduling differences.')
    write(HERE/'control_extension.json',meta)
    while not json.loads((HERE/'status.json').read_text()).get('completed',False):time.sleep(10)
    assert all(digest(HERE/'src'/f)==h for f,h in protocol['sources'].items())
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    meta['started_utc']=datetime.now(timezone.utc).isoformat();write(HERE/'control_extension.json',meta)
    print('STARTED full enhanced 20-box control',meta['started_utc'],flush=True)
    subprocess.run([sys.executable,str(HERE/'run.py'),'--case','ep3-20-F-C-50','--variant','enhanced'],env=env,cwd=ROOT,check=True)
    meta['completed_utc']=datetime.now(timezone.utc).isoformat();write(HERE/'control_extension.json',meta)
    print('COMPLETE positive-control extension',flush=True)
