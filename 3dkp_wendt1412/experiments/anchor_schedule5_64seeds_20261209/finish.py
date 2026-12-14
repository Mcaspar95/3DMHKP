"""Fresh-seed primary results and separately labelled pooled descriptive results."""
import json,statistics
from pathlib import Path
import numpy as np
from controller_utils import save
R=Path(__file__).resolve().parent

def summarize(data):
    n=len(next(iter(data.values())))
    assert all(len(v)==n for v in data.values())
    rng=np.random.default_rng(20261210)
    indexes=rng.integers(0,n,(50000,n))
    control=np.array(data['constant_56.2682'])
    output=[]
    for name,p in data.items():
        delta=np.array(p)-control
        draws=delta[indexes].mean(axis=1)
        output.append(dict(schedule=name,seeds=n,mean=statistics.mean(p),median=statistics.median(p),
            best=max(p),worst=min(p),mean_difference_vs56=float(delta.mean()),
            wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()),
            paired_bootstrap_ci95=np.percentile(draws,[2.5,97.5]).tolist(),
            bonferroni_16_comparisons_bootstrap_interval=np.percentile(draws,[2.5/16,100-2.5/16]).tolist()))
    return sorted(output,key=lambda r:r['mean'],reverse=True)

if __name__=='__main__':
    new=json.loads((R/'suite/profits.json').read_text())
    old=json.loads((R/'original16_profits.json').read_text())
    assert set(new)==set(old) and all(len(v)==64 for v in new.values())
    audits=[json.loads(p.read_text()) for p in (R/'suite').rglob('audit.json')]
    assert len(audits)==1088 and all(a['status']=='passed' for a in audits)
    results=[json.loads(p.read_text()) for p in (R/'suite').rglob('result.json')]
    save(R/'fresh64.json',summarize(new))
    save(R/'pooled80.json',summarize({k:old[k]+new[k] for k in new}))
    save(R/'audit_summary.json',dict(runs=len(results),audits=len(audits),all_passed=True,
        maximum_controller_wait_seconds=max(r['controller_wait_seconds'] for r in results)))
    save(R/'final_status.json',dict(status='complete',fresh_seeds=64,total_seeds=80,
        note='Fresh64 is primary validation; pooled80 includes original selection data. Bootstrap multiplicity adjustment is approximate.'))
