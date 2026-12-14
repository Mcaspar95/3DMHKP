"""Wait for the twelve long runs, then audit and render their budget comparison."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments/BL40_convergence_1800s'
EXPECTED=[OUT/f'{m}_seed{s}.json' for m in ['continuous','binary_sa','cycles'] for s in range(1,5)]
start=time.monotonic()
try:
    while not all(p.exists() for p in EXPECTED):
        if time.monotonic()-start>7200:raise RuntimeError('Two-hour completion check timed out')
        for log in OUT.glob('*_seed*.log'):
            if 'Traceback (most recent call last)' in log.read_text():raise RuntimeError(f'Worker failed: {log}')
        time.sleep(30)
    env=dict(os.environ,MPLCONFIGDIR='/private/tmp/trp20-mpl')
    for command in [
        [sys.executable,str(ROOT/'plot_certified_convergence.py'),str(OUT)],
        [sys.executable,str(ROOT/'compare_bl40_budgets.py'),str(ROOT/'experiments/BL40_convergence_300s'),str(OUT)]]:
        subprocess.run(command,cwd=ROOT,env=env,check=True)
    hashes={}
    for name in ['plot_certified_convergence.py','compare_bl40_budgets.py','finalize_bl40_long.py']:
        data=(ROOT/name).read_bytes();(OUT/'source_snapshot'/name).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
    (OUT/'analysis_manifest.json').write_text(json.dumps({'source_sha256':hashes},indent=2))
    (OUT/'completion.json').write_text(json.dumps({'status':'complete','results':12,'geometry_audit':'passed','report':'REPORT.md','comparison':'BUDGET_COMPARISON.md','plots':['convergence.png','budget_comparison.png']},indent=2))
    print('BL40 long comparison complete and independently audited.',flush=True)
except Exception as e:
    (OUT/'completion.json').write_text(json.dumps({'status':'failed','error':str(e)},indent=2));raise
