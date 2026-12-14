"""Compare completed BL40 benchmark horizons without conflating restarts and resumes."""
import argparse
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_certified_convergence import LABELS,COLORS,at

def main():
    parser=argparse.ArgumentParser();parser.add_argument('short',type=Path);parser.add_argument('long',type=Path);args=parser.parse_args()
    manifests=[json.loads((p/'manifest.json').read_text()) for p in [args.short,args.long]]
    for key in ['instance_sha256','seeds','population','rotation','optimum']:
        assert manifests[0][key]==manifests[1][key]
    opt=manifests[0]['optimum'];fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained',sharey=True)
    rows=[]
    for ax,method in zip(axes,LABELS):
        totals=[]
        for folder,manifest,style in zip([args.short,args.long],manifests,['--','-']):
            curves=[];profits=[]
            for seed in manifest['seeds']:
                r=json.loads((folder/f'{method}_seed{seed}.json').read_text())
                if method=='cycles':curve=[(h['seconds'],max(h['best_revenues'])) for h in r['history']];profit=max(r['best_revenues'])
                else:curve=[(h['seconds'],h['profit']) for h in r['history']];profit=r['profit']
                curves.append(curve);profits.append(profit)
            duration=manifest['seconds_per_run'];grid=list(range(int(duration)+1))
            ax.step([t/60 for t in grid],[st.mean(at(c,t) for c in curves) for t in grid],where='post',ls=style,color=COLORS[method],label=f'{duration/60:g}-minute schedule',lw=2)
            totals.append({'seconds':duration,'seed_revenues':profits,'mean':st.mean(profits),'best':max(profits),'optimal_seeds':profits.count(opt)})
        row={'method':method,'short':totals[0],'long':totals[1],'mean_gain':totals[1]['mean']-totals[0]['mean'],'best_gain':totals[1]['best']-totals[0]['best']};rows.append(row)
        ax.axhline(opt,color='#555',ls=':',label=f'Optimum {opt:,}');ax.grid(alpha=.2);ax.set(title=LABELS[method],xlabel='Elapsed minutes',ylim=(0,opt*1.05));ax.legend(fontsize=8,loc='lower right')
    axes[0].set_ylabel('Mean of four run-best feasible revenues')
    fig.suptitle('BL40: longer fresh runs, with each schedule stretched to its own budget')
    fig.savefig(args.long/'budget_comparison.png',dpi=160);plt.close(fig)
    lines=['# BL40 time-budget comparison','', 'Both experiments use four seeds and 20 candidates per run, fixed input orientations, four workers sharing the GPU, and the same search parameters. The longer experiment starts fresh and stretches each method’s schedule over the new horizon; it does not resume the earlier final states.','',
           '| Method | 5-minute mean | 30-minute mean | Mean gain | 5-minute best | 30-minute best |','|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {LABELS[r['method']]} | {r['short']['mean']:,.2f} | {r['long']['mean']:,.2f} | {r['mean_gain']:+,.2f} | {r['short']['best']:,.0f} | {r['long']['best']:,.0f} |")
    lines+=['','![Budget comparison](budget_comparison.png)','','Long-run packings were independently audited by `plot_certified_convergence.py`; full convergence and protocol are in [REPORT.md](REPORT.md).','']
    (args.long/'budget_comparison.json').write_text(json.dumps(rows,indent=2));(args.long/'BUDGET_COMPARISON.md').write_text('\n'.join(lines));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
