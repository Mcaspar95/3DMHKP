"""Held-out paired comparisons and plots; no policy selection from test results."""
import json, statistics, sys
from pathlib import Path
import numpy as np
from controller_utils import save

def make_report(suite):
    suite = Path(suite)
    results = json.loads((suite/'test_results.json').read_text())
    manifest = json.loads((suite/'manifest.json').read_text())
    assert all(len(v)==16 for v in results.values())
    rng = np.random.default_rng(55001)
    summary = {}
    for name, profits in results.items():
        summary[name] = dict(mean=statistics.mean(profits),median=statistics.median(profits),
            best=max(profits),worst=min(profits),sample_sd=statistics.stdev(profits),paired={})
        for baseline in ['native','reference','oldppo101','oldppo202']:
            if baseline == name:
                continue
            delta = np.asarray(profits)-np.asarray(results[baseline])
            ci = np.percentile(rng.choice(delta,(20000,16),replace=True).mean(axis=1),[2.5,97.5])
            summary[name]['paired'][baseline] = dict(mean_profit_difference=float(delta.mean()),
                percent_difference_of_means=100*float(delta.mean())/statistics.mean(results[baseline]),
                wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()),
                paired_bootstrap_95ci=ci.tolist())
    save(suite/'summary.json',dict(methods=summary,
        selection=json.loads((suite/'selection.json').read_text()),
        limitation='Single packing instance, two independent training runs, 16 held-out solver seeds; exploratory confidence intervals.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(13,4.7))
    training = json.loads((suite/'training.json').read_text())
    for replica in [101,202]:
        rows = [r for r in training if r['model_seed']==replica]
        axes[0].plot([r['batch']*8 for r in rows],[r['mean'] for r in rows],label=f'PPO training {replica}')
    axes[0].set(xlabel='Training episodes per model',ylabel='Mean terminal best profit (8 runs)',title='Training batches (different seeds)')
    axes[0].legend()
    for name,profits in results.items():
        axes[1].plot(range(1,17),profits,'.-',label=name)
    axes[1].set(xlabel='Held-out paired seed',ylabel='Best packing profit at deadline',title=f"{manifest['budget_seconds']:g}-second held-out comparison")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(suite/'comparison.png',dpi=180)
    plt.close(fig)
    grid = np.linspace(0,manifest['budget_seconds'],61)
    fig,ax = plt.subplots(figsize=(8,4.7))
    curves = {}
    for name in results:
        rows = []
        for seed in manifest['test_seeds']:
            history = [json.loads(x) for x in (suite/'test'/name/f'seed{seed}'/'history.jsonl').read_text().splitlines()]
            times = np.asarray([h['seconds'] for h in history])
            profits = np.asarray([h['best'] for h in history])
            rows.append(profits[np.maximum(0,np.searchsorted(times,grid,side='right')-1)])
        mean = np.asarray(rows).mean(axis=0)
        curves[name] = mean.tolist()
        ax.plot(grid,mean,label=name)
    ax.set(xlabel='Elapsed seconds',ylabel='Population mean best-so-far profit',title='Held-out convergence (16 seeds per method)')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(suite/'convergence.png',dpi=180)
    plt.close(fig)
    save(suite/'convergence.json',dict(seconds=grid.tolist(),mean_best_profit=curves))

if __name__ == '__main__':
    make_report(sys.argv[1])
