"""Queue the authorized population study behind the cooperation study."""
import json,subprocess,sys,time
from pathlib import Path
from benchmark_anchor_population import atomic
ROOT=Path(__file__).resolve().parent
state=ROOT/'experiments/EP60_anchor_population_queue.json'
previous=ROOT/'experiments/EP60_anchor_high_cooperation_stages'
try:
    atomic(state,dict(status='queued',waiting_for=str(previous/'completion.json')))
    while not (previous/'completion.json').exists():
        if (previous/'failure.json').exists():raise RuntimeError('Prior cooperation study failed; inspect before starting population study')
        time.sleep(30)
    assert json.loads((previous/'completion.json').read_text())['status']=='complete'
    out=ROOT/'experiments/EP60_anchor_population_10800s'
    if out.exists():raise RuntimeError('Output already exists; refusing to overwrite provenance')
    atomic(state,dict(status='running',output=str(out)))
    subprocess.run([sys.executable,str(ROOT/'benchmark_anchor_population.py'),'--output',str(out),'--seconds','10800','--seeds','4'],check=True)
    result=json.loads((out/'completion.json').read_text())
    assert result['status']=='complete' and result['scored_runs']==16
    atomic(state,dict(status='complete',output=str(out)))
except Exception as exc:
    atomic(state,dict(status='failed',error=repr(exc)));raise
