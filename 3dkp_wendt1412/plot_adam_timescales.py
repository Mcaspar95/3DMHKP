"""Render raw Adam objective/geometry trajectories; no repaired solutions."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VARIANTS=('baseline','slow','alternate10','alternate50')
COLORS=dict(zip(VARIANTS, ['#2764c4','#258448','#b45532','#7952a3']))
LABELS=dict(zip(VARIANTS, ['Original Adam','Inclusion LR ÷ 10','Slow inclusion every 10 steps','Slow inclusion every 50 steps']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args(); out=args.directory
    runs={v:json.loads((out/f'{v}.json').read_text()) for v in VARIANTS}
    manifest=json.loads((out/'manifest.json').read_text())
    assert len({d['initial_state_sha256'] for d in runs.values()})==1
    assert len({d['input_sha256'] for d in runs.values()})==1
    for name,digest in manifest['source_sha256'].items():
        assert hashlib.sha256((out/'source_snapshot'/name).read_bytes()).hexdigest()==digest
    for d in runs.values():
        assert d['repair'] is False
        assert hashlib.sha256(json.dumps(d['initial_state']).encode()).hexdigest()==d['initial_state_sha256']
        for row in d['history']:
            for revenue,overlap,integral,net in zip(row['soft_revenue'],row['overlap_penalty'],row['integrality_penalty'],row['net_soft_objective']):
                assert abs(net-(revenue-overlap-integral)) <= max(2.,abs(net)*1e-5)

    def curve(ax,run,key,color,label=None,factor=1,band=False):
        h=run['history']; times=[r['seconds'] for r in h]
        values=[[v*factor for v in r[key]] for r in h]
        ax.plot(times,[st.mean(v) for v in values],color=color,label=label,linewidth=1.7)
        if band:
            ax.fill_between(times,[min(v) for v in values],[max(v) for v in values],color=color,alpha=.1)

    # Entire population at every sample, never a best-so-far selection.
    fig,axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    for variant,d in runs.items():
        color=COLORS[variant]; label=LABELS[variant]
        curve(axes[0,0],d,'soft_revenue',color,label,band=True)
        curve(axes[0,1],d,'net_soft_objective',color,label)
        curve(axes[1,0],d,'overlap_penalty',color,label)
        curve(axes[1,1],d,'integrality_penalty',color,label)
        curve(axes[2,0],d,'near_zero_count',color,label)
        curve(axes[2,1],d,'weighted_overlap_container_fraction',color,label,factor=100)
    titles=['Soft revenue Σ rᵢaᵢ (shade: chain range)','Net objective = revenue − both penalties',
            'Weighted smooth overlap penalty','Weighted integrality penalty',
            'Boxes Adam excludes itself: a ≤ 0.01','Exact overlap volume weighted by aᵢaⱼ']
    units=['Profit units','Profit units','Profit units','Profit units','Mean boxes per chain','% of container volume (pairwise sum)']
    for ax,title,unit in zip(axes.flat,titles,units):
        ax.set(title=title,ylabel=unit,xlabel='Elapsed seconds',xlim=(0,manifest['seconds']))
        ax.grid(alpha=.18)
    for ax in [axes[0,1],axes[1,0]]:
        ax.set_yscale('symlog',linthresh=100)
    axes[1,0].set_ylim(bottom=0)
    axes[1,1].set_ylim(bottom=0)
    axes[1,1].ticklabel_format(axis='y',style='plain',useOffset=False)
    axes[2,1].set_yscale('symlog',linthresh=1e-7)
    axes[2,1].set_ylim(bottom=0)
    axes[2,0].set_ylim(0,len(runs['baseline']['ids']))
    axes[0,0].legend(fontsize=9,loc='best')
    fig.suptitle('Raw Adam, no box-deletion repair · ep3-60-U-R-90\nMeans of 20 identical initial chains per schedule · seed 1 · four shared-GPU workers',fontsize=13)
    fig.savefig(out/'penalty_comparison.png',dpi=160); plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for v,d in runs.items():
        for ax,key in zip(axes,['soft_revenue','near_zero_count','weighted_overlap_container_fraction']):
            curve(ax,d,key,COLORS[v],LABELS[v])
    for ax,title in zip(axes,['Soft revenue','Boxes excluded: a ≤ 0.01','Weighted pairwise overlap / container']):
        ax.set(title=title,xlabel='Elapsed seconds',xlim=(0,10)); ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    axes[2].set_yscale('symlog',linthresh=1e-7); axes[2].set_ylim(bottom=0)
    fig.suptitle('First 10 seconds: does slower inclusion leave time for relocation?')
    fig.savefig(out/'early_comparison.png',dpi=160); plt.close(fig)

    # Baseline first seconds make the initial deletion-by-gradient visible.
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    baseline=runs['baseline']
    for ax in axes[0]:
        for key,color,label in [('soft_revenue','#2764c4','Soft revenue'),('overlap_penalty','#b45532','Overlap penalty'),
                                ('integrality_penalty','#7952a3','Integrality penalty'),('net_soft_objective','#258448','Net objective')]:
            curve(ax,baseline,key,color,label)
        ax.set_yscale('symlog',linthresh=100)
        ax.set(ylabel='Profit units',xlabel='Elapsed seconds')
        ax.grid(alpha=.18)
    axes[0,0].set(title='Original Adam: first 10 seconds',xlim=(0,10))
    axes[0,1].set(title='Original Adam: full run',xlim=(0,manifest['seconds']))
    axes[0,0].legend(fontsize=8)
    for key,color,label in [('near_zero_count','#b45532','a ≤ 0.01'),('fractional_count','#7952a3','0.01 < a < 0.99'),
                            ('threshold_box_count','#2764c4','a ≥ 0.5')]:
        curve(axes[1,0],baseline,key,color,label)
    axes[1,0].set(title='Inclusion changes made by Adam',ylabel='Mean boxes per chain',xlabel='Elapsed seconds',xlim=(0,10),ylim=(0,len(baseline['ids'])))
    axes[1,0].legend(fontsize=8); axes[1,0].grid(alpha=.18)
    for variant,d in runs.items():
        curve(axes[1,1],d,'threshold_overlap_container_fraction',COLORS[variant],LABELS[variant],factor=100)
    axes[1,1].set(title='Exact overlap after thresholding only (a ≥ 0.5)',ylabel='% container volume (pairwise sum)',xlabel='Elapsed seconds',xlim=(0,manifest['seconds']))
    axes[1,1].set_yscale('symlog',linthresh=1e-7); axes[1,1].set_ylim(bottom=0); axes[1,1].legend(fontsize=8); axes[1,1].grid(alpha=.18)
    fig.suptitle('Raw state diagnostics: thresholding is measured, never applied to the optimizer',fontsize=13)
    fig.savefig(out/'baseline_detail.png',dpi=160); plt.close(fig)

    lines=['# Adam with slower inclusion updates','',
       'No feasible-subset extraction or box-deletion repair was called. Every box remains in the optimizer state. '
       'Only Adam can change its inclusion. Plots show means across all 20 chains, not best-so-far archives. '
       f"Four schedules used identical seed-{manifest['seed']} initial states and {manifest['seconds']:g}-second budgets concurrently on the shared GPU.", '',
       'The objective is soft revenue minus weighted smooth overlap penalty minus weighted integrality penalty. '
       'Wall constraints are enforced by projection and have no penalty term. Smoothing decreases from 0.03 to 0.0001; '
       'the integrality coefficient increases from 0 to 0.5. The objective therefore changes during the run. '
       'All variants use overlap coefficient 10 and position learning rate 0.01. Original Adam uses inclusion learning rate 0.03; all alternatives use 0.003 with a maximum inclusion change of 0.01 per update. Alternating variants freeze inclusion for the first 100 position steps, then update it every 10 or 50 steps. Inclusion moments are frozen between inclusion updates, with a separate bias-correction clock. No inclusion floor is imposed.', '',
       '| Schedule | Final mean soft revenue | Mean overlap penalty | Mean integrality penalty | Mean excluded boxes (a ≤ .01) | Fractional boxes |',
       '|---|---:|---:|---:|---:|---:|']
    for v,d in runs.items():
        last=d['history'][-1]
        vals=[st.mean(last[k]) for k in ['soft_revenue','overlap_penalty','integrality_penalty','near_zero_count','fractional_count']]
        lines.append(f'| {LABELS[v]} | '+' | '.join(f'{x:,.3f}' for x in vals)+' |')
    lines += ['', '| Schedule | Position updates | Inclusion updates | Best overlap-free thresholded revenue (before wall check) |', '|---|---:|---:|---:|']
    for v,d in runs.items():
        config=d['update_config']
        updates=max(0,(d['steps']-config['delay'])//config['every'])
        clean=[a['threshold_revenue'] for a in d['final_cpu_audit'] if a['overlap_pairs']==0]
        lines.append(f"| {LABELS[v]} | {d['steps']} | {updates} | {max(clean) if clean else 'none'} |")
    lines += ['', '| Schedule | CPU overlap-free thresholded chains | Strictly feasible chains | Best strictly feasible thresholded revenue | Maximum wall excursion |',
              '|---|---:|---:|---:|---:|']
    for v,d in runs.items():
        audits=d['final_cpu_audit']; valid=[a['threshold_revenue'] for a in audits if a['feasible']]
        lines.append(f"| {LABELS[v]} | {sum(a['overlap_pairs']==0 for a in audits)}/{d['population']} | {len(valid)}/{d['population']} | {max(valid) if valid else 'none'} | {max(a['maximum_wall_excursion'] for a in audits):.3g} |")
    lines += ['', 'Thresholded geometry is a diagnostic: it selects a ≥ 0.5 without deleting conflicting boxes or moving coordinates. '
       'Soft revenue is not a feasible whole-box profit. CPU checks use original dimensions and unmodified positions; '
       'float32 wall-rounding excursions can therefore make the strict feasibility count smaller than the overlap-free count. '
       'Exact overlap is reported separately because the smooth penalty is neither exact intersection volume nor a feasibility certificate. '
       'Pairwise overlap-volume sums can double-count space and are not union volume.', '',
       'This is one initialization seed with 20 chains, not a four-seed performance benchmark. Two targeted unit tests passed; '
       'tests verify baseline equivalence, frozen inclusion and moments, and the first inclusion update using its own Adam clock. The metric and strict geometry audit implementations are unchanged from the previous diagnostic. '
       'Initial-state and source hashes were checked. Histories are sampled every approximately 0.25 seconds.', '',
       '![Timescale comparison](penalty_comparison.png)', '', '![Early comparison](early_comparison.png)', '', '![Baseline detail](baseline_detail.png)', '']
    (out/'REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:25]))

if __name__=='__main__':
    main()
