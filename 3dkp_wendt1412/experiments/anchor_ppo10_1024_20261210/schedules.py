"""Summarize actual recorded temperature policies; no new solver runs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
if __name__=='__main__':
    out={};fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for row,arm in enumerate(['prior','scratch']):
        out[arm]={}
        for col,replica in enumerate([101,202]):
            curves={};ax=axes[row,col]
            for cp in [0,16,32,64,96,128]:
                paths=sorted((R/arm/'suite/validation'/f'model{replica}_c{cp}_deterministic').glob('seed*/trajectory.json'))
                if not paths and cp<=16:
                    previous=R.parent/'anchor_ppo10_geometric_pair_20261210'
                    paths=sorted((previous/arm/'suite/validation'/f'model{replica}_c{cp}_deterministic').glob('seed*/trajectory.json'))
                assert len(paths)==8
                temps=np.array([[t['temperature'] for t in json.loads(p.read_text())['transitions']] for p in paths])
                assert temps.shape==(8,20)
                curve=dict(geomean=np.exp(np.log(temps).mean(axis=0)).tolist(),min=temps.min(axis=0).tolist(),max=temps.max(axis=0).tolist())
                curves[str(cp)]=curve
                ax.plot(np.arange(20)*.5,curve['geomean'],label='Initial' if cp==0 else f'After {cp*8} episodes')
            paths=sorted((R/arm/'suite/test'/f'ppo{replica}').glob('seed*/trajectory.json'))
            assert len(paths)==64
            temps=np.array([[t['temperature'] for t in json.loads(p.read_text())['transitions']] for p in paths])
            curves['selected_test']=dict(geomean=np.exp(np.log(temps).mean(axis=0)).tolist(),q10=np.percentile(temps,10,axis=0).tolist(),q90=np.percentile(temps,90,axis=0).tolist())
            out[arm][str(replica)]=curves
            ax.set(title=f'{arm.capitalize()} learner {replica}',xlabel='Seconds within the 10-second run',ylabel='Temperature (log scale)')
            ax.set_yscale('log');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Deterministic policy evolution on the same eight validation seeds\nGeometric mean temperatures from actual closed-loop trajectories')
    fig.tight_layout();fig.savefig(R/'policy_schedules.png',dpi=180);plt.close(fig)
    (R/'policy_schedules.json').write_text(json.dumps(out,indent=2))
