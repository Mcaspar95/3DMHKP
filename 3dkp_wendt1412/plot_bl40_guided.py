"""Plot best-so-far histories from the paired BL40 guidance experiment."""
import json
import argparse
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--run-dir', type=Path, default=Path(__file__).resolve().parent / 'experiments/BL40_guided_300s')
run = parser.parse_args().run_dir.resolve()
data = json.loads((run / 'results.json').read_text())
rows = data['results']
budget = data['metadata']['seconds_per_run']
assert len(rows) == 2 * data['metadata']['seeds']
variants = [('slow_random', 'Random', '#2563eb'),
            ('slow_guided80', '80% guided', '#d97706')]
count = data['metadata']['seeds']
height = math.ceil(count / 2)
fig, axes = plt.subplots(height, 2, figsize=(10, 3.5 * height), sharex=True, sharey=True, squeeze=False,
                         layout='constrained')
for seed, ax in enumerate(axes.flat, 1):
    if seed > count:
        ax.set_visible(False)
        continue
    for variant, label, color in variants:
        row = next(r for r in rows if r['seed'] == seed and r['variant'] == variant)
        h = np.asarray(row['history'])
        assert np.all(np.diff(h[:, 0]) >= 0)
        assert h[-1, 1] == row['objective']
        ax.step(np.r_[h[:, 0], budget], np.r_[h[:, 1], row['objective']],
                where='post', label=label, color=color)
    ax.axhline(45331, color='#64748b', linestyle='--', label='Optimum: 45,331')
    ax.set(title=f'Seed {seed}', xlim=(0, budget), ylim=(35000, 45800))
    ax.grid(alpha=.2)
axes[0, 0].legend(fontsize=8)
fig.suptitle('BL40, fixed orientations: guided versus random SA\nBest-so-far profit; vertical axis zoomed')
fig.supxlabel('Elapsed seconds per run')
fig.supylabel('Best-so-far revenue')
fig.savefig(run / 'progress.png', dpi=180)
fig.savefig(run / 'progress.pdf')
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
grid = np.unique(np.r_[0, budget, *[np.asarray(r['history'])[:, 0] for r in rows]])
for variant, label, color in variants:
    curves = []
    for row in rows:
        if row['variant'] == variant:
            h = np.asarray(row['history'])
            curves.append(h[np.searchsorted(h[:, 0], grid, side='right') - 1, 1])
    curves = np.asarray(curves)
    lo, hi = np.percentile(curves, [25, 75], axis=0)
    ax.fill_between(grid, lo, hi, step='post', color=color, alpha=.15)
    ax.step(grid, curves.mean(axis=0), where='post', color=color, label=label)
ax.axhline(45331, color='#64748b', linestyle='--', label='Optimum: 45,331')
ax.set(xlim=(0, budget), ylim=(35000, 45800), xlabel='Elapsed seconds per run',
       ylabel='Best-so-far revenue', title=f'BL40, fixed orientations: {count} paired seeds\nMean and middle 50% of seeds; vertical axis zoomed')
ax.legend()
ax.grid(alpha=.2)
fig.savefig(run / 'mean_progress.png', dpi=180)
fig.savefig(run / 'mean_progress.pdf')
