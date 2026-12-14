"""Validate and plot the rigid-box dynamics ablation."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from spring_3dkp_experiment import VARIANTS, valid

LABELS=dict(zip(VARIANTS,['Collision relaxation','+ Inertia','+ Compaction','+ Compression–release / shake']))
COLORS=dict(zip(VARIANTS,['#2764c4','#258448','#b45532','#7952a3']))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args();out=args.directory
    runs={v:json.loads((out/f'{v}.json').read_text()) for v in VARIANTS}
    manifest=json.loads((out/'manifest.json').read_text())
    assert len({d['initial_sha256'] for d in runs.values()})==1
    for name,digest in manifest['source_sha256'].items():
        assert hashlib.sha256((out/'source_snapshot'/Path(name).name).read_bytes()).hexdigest()==digest
    from instance_io import load_instance
    original=load_instance(out/'source_snapshot'/'ep3-60-U-R-90.json',gamma=0)
    for d in runs.values():
        assert hashlib.sha256(json.dumps(d['initial']).encode()).hexdigest()==d['initial_sha256']
        assert all(valid(p,a,d['dimensions'],d['container']) for p,a in zip(d['best_positions'],d['best_active']))
        assert d['dimensions']==[list(original['items'][i]) for i in d['ids']]
        for aa,revenue in zip(d['best_active'],d['best_revenues']):
            assert sum(original['revenues'][i] for i,a in zip(d['ids'],aa) if a)==revenue
        for prev,nxt in zip(d['history'],d['history'][1:]):
            assert all(y>=x for x,y in zip(prev['best_revenues'],nxt['best_revenues']))
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for v,d in runs.items():
        h=d['history'];t=[r['seconds'] for r in h]
        axes[0].plot(t,[st.mean(r['best_revenues']) for r in h],label=LABELS[v],color=COLORS[v],linewidth=2)
        axes[1].plot(t,[max(r['best_revenues']) for r in h],label=LABELS[v],color=COLORS[v],linewidth=2)
    for ax,title in zip(axes,['Mean best feasible revenue across 20 chains','Best feasible revenue across 20 chains']):
        ax.set(title=title,xlabel='Elapsed seconds',ylabel='Revenue',xlim=(0,manifest['seconds']));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Rigid boxes: dynamics ablation · ep3-60-U-R-90\nShared feasible warm start and insertion/replacement search · shared GPU')
    fig.savefig(out/'convergence.png',dpi=170);plt.close(fig)
    initial=runs['relaxation']['initial_revenues']
    lines=['# Rigid-box dynamics comparison','',
           f"Four variants ran concurrently for {manifest['seconds']:g} seconds each on a shared Metal GPU. Each has 20 chains and proposal seed {manifest['seed']}. All start from identical feasible warm starts: mean revenue {st.mean(initial):,.2f}, best {max(initial):,.0f}.",'',
           'Starting packings come from the prior Adam every-10-inclusion-step run. Only wall roundoff is clamped before float32 conversion, followed by strict CPU validation; no boxes are deleted. The experiment uses original full-size, fixed-orientation boxes and physical coordinates. A conservative GPU clearance check screens candidates; every archived packing is checked for exact containment and pairwise non-overlap on the CPU. No box-deletion repair is applied.','',
           '| Dynamics | Mean best revenue | Best revenue | Mean gain from initial | Feasible trials / proposed chains | Relaxation steps |',
           '|---|---:|---:|---:|---:|---:|']
    for v,d in runs.items():
        lines.append(f"| {LABELS[v]} | {st.mean(d['best_revenues']):,.2f} | {max(d['best_revenues']):,.0f} | {st.mean(d['best_revenues'])-st.mean(initial):,.2f} | {d['feasible_trials']}/{d['attempts']*d['population']} | {d['steps']} |")
    lines+=['','## Protocol','',
            'All variants use the same outer search: propose one excluded box with probability proportional to revenue; with 35% probability also remove one uniformly selected included box as an explicit replacement move. Newly inserted boxes start at random in-bounds positions. Inclusion remains fixed throughout each relaxation attempt, lasting up to 0.75 seconds. Failed attempts roll back. Feasible worse replacements can be accepted with an annealed Metropolis temperature from 5,000 to 100; each chain retains its best strictly feasible archive. These selection moves are search proposals, not repair of overlapping results.','',
            'Collision forces use minimum separating translation distances with a 0.02-coordinate-unit clearance, stiffness 0.35, and force division by the square root of the contact count. Velocity components are capped at 3 coordinate units per step. The inertia coefficient is 0 for relaxation and 0.8 for the other variants; forces are scaled by one minus that coefficient to preserve steady velocity under constant force. Walls clamp motion and zero the corresponding velocity component.','',
            'Compaction adds acceleration-like drift of magnitude 0.025 per axis toward the lower corner for the first 60% of an attempt, then releases it for settling. Cycles instead choose a random corner per chain, reverse that direction at 30% of the attempt, apply one velocity perturbation with standard deviation 0.5, and release pressure after 60%. The cycle variant tests a package of direction reversal and shaking, not each component separately.','',
            'The GPU overlap screen requires a 0.0001-unit separation margin to guard against float32 contact rounding; the CPU remains authoritative. All chains share the same initial state and proposal rules. Paths diverge after different acceptance decisions. Four workers share the GPU; wall-time budgets do not imply equal iteration counts. Best-over-20 and mean-over-20 are distinct statistics. This is a warm-start single-seed diagnostic, not a matched comparison to earlier from-scratch SA runs and not a multi-seed statistical conclusion.','',
            'Three targeted tests passed: containment/coincident-center separation, wall projection and inactive-box handling, and strict geometry validation of starting states. Source/input hashes and every final archived packing were rechecked by this report generator.','',
            '![Convergence](convergence.png)','']
    means={v:st.mean(d['best_revenues']) for v,d in runs.items()}
    lines+=['## Interpretation','',
            f"Inertia changed mean best revenue by {100*(means['inertia']/means['relaxation']-1):+.2f}% relative to collision relaxation. Adding steady corner compaction changed it by {100*(means['compaction']/means['inertia']-1):+.2f}% relative to inertia. The cycle/shaking package changed it by {100*(means['cycles']/means['inertia']-1):+.2f}% relative to inertia.",'',
            'The best individual packing and the highest population mean need not come from the same variant. The continuing late improvements indicate that these runs have not completely stagnated, but do not establish eventual convergence to the published reference. These results support retaining inertia; they do not support this particular fixed-corner pressure schedule. Pressure strength, episode length, direction reversal, and shaking have not been individually tuned or isolated.','',
            'This solver combines continuous motion with discrete insertion/replacement choices. The substantial gain from the starting Adam packings cannot be attributed solely to motion: all four variants also gained the common outer search. Failed insertions roll back the entire attempted motion, which may limit the benefit of precompaction.','',
            f"CPU roundoff rejections during the final runs: {sum(d['roundoff_rejections'] for d in runs.values())}. All {sum(d['population'] for d in runs.values())} final archived packings passed the independent strict CPU audit.",'']
    (out/'REPORT.md').write_text('\n'.join(lines));print('\n'.join(lines[:17]))

if __name__=='__main__':main()
