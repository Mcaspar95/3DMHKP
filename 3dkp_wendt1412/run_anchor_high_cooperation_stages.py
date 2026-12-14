"""Authorized staged cooperation comparison: fresh 300/900/3600s runs."""
import json, os, subprocess, sys
from pathlib import Path
from benchmark_anchor_high_cooperation import atomic
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'experiments/EP60_anchor_high_cooperation_stages'

def main():
    BASE.mkdir(exist_ok=True)
    all_methods=['f095_c30','f095_c50','f095_c70','f095_c100']
    stages=[]
    for seconds in [300,900,3600]:
        methods=all_methods
        if seconds==3600:
            rows=json.loads((ROOT/'experiments/EP60_anchor_high_cooperation_900s/summary.json').read_text())['rows']
            ranked=sorted((r for r in rows if r['method']!='f095_c30'),key=lambda r:(-r['mean'],-r['best'],r['method']))
            methods=['f095_c30']+[r['method'] for r in ranked[:2]]
        out=ROOT/f'experiments/EP60_anchor_high_cooperation_{seconds}s'
        atomic(BASE/'status.json',dict(status='running',seconds=seconds,methods=methods,completed_stages=stages))
        # Never overwrite an existing launch's provenance or results.
        if out.exists(): raise RuntimeError(f'Output already exists: {out}; inspect before recovery')
        with (out.parent/(out.name+'.launch.log')).open('w') as log:
            subprocess.run([sys.executable,str(ROOT/'benchmark_anchor_high_cooperation.py'),'--seconds',str(seconds),'--seeds','4','--methods',','.join(methods),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,check=True)
        complete=json.loads((out/'completion.json').read_text())
        if complete['status']!='complete' or complete['scored_runs']!=4*len(methods): raise RuntimeError(f'Stage audit incomplete: {out}')
        stages.append(dict(seconds=seconds,methods=methods,path=str(out)))
        atomic(BASE/'status.json',dict(status='stage_complete',completed_stages=stages))
        print(f'Completed {seconds}s: {methods}',flush=True)
    atomic(BASE/'completion.json',dict(status='complete',stages=stages))

if __name__=='__main__':
    try: main()
    except Exception as exc:
        atomic(BASE/'failure.json',dict(error=repr(exc)));raise
