"""Render live or completed long-run convergence and the rolling plateau criterion."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from spring_3dkp_experiment import valid


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args();out=args.directory
    d=json.loads((out/'checkpoint.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
    for name,digest in manifest['source_sha256'].items():
        assert hashlib.sha256((out/'source_snapshot'/Path(name).name).read_bytes()).hexdigest()==digest
    assert all(valid(p,a,d['dimensions'],d['container']) for p,a in zip(d['best_positions'],d['best_active']))
    assert all(valid(p,a,d['dimensions'],d['container']) for p,a in zip(d['current_positions'],d['current_active']))
    from instance_io import load_instance
    original=load_instance(out/'source_snapshot'/'ep3-60-U-R-90.json',gamma=0)
    assert d['dimensions']==[list(original['items'][i]) for i in d['ids']]
    for aa,revenue in zip(d['best_active'],d['best_revenues']):
        assert sum(original['revenues'][i] for i,a in zip(d['ids'],aa) if a)==revenue
    assert hashlib.sha256(json.dumps(d['initial']).encode()).hexdigest()==d['initial_sha256']
    h=d['history'];t=[r['seconds']/60 for r in h];means=[st.mean(r['best_revenues']) for r in h]
    for prev,nxt in zip(h,h[1:]):assert all(y>=x for x,y in zip(prev['best_revenues'],nxt['best_revenues']))
    fig,axes=plt.subplots(2,1,figsize=(11,8),layout='constrained',sharex=True)
    axes[0].fill_between(t,[min(r['best_revenues']) for r in h],[max(r['best_revenues']) for r in h],color='#2764c4',alpha=.1,label='Range of 20 chain incumbents')
    axes[0].plot(t,means,color='#2764c4',linewidth=2,label='Population mean of best feasible revenue')
    axes[0].plot(t,[max(r['best_revenues']) for r in h],color='#b45532',linewidth=1.7,label='Best feasible packing')
    axes[0].axhline(550375,color='#555555',linestyle=':',linewidth=1,label='Published fixed-orientation reference 550,375')
    axes[0].set(ylabel='Revenue',title='Compression–release and shaking: continuation from the saved 300-second incumbents')
    axes[0].legend(fontsize=8,loc='lower right');axes[0].grid(alpha=.2)
    times=[];gains=[];thresholds=[];j=0
    for r in h:
        if r['seconds']<d['plateau_window']:continue
        while j+1<len(h) and h[j+1]['seconds']<=r['seconds']-d['plateau_window']:j+=1
        old=st.mean(h[j]['best_revenues']);new=st.mean(r['best_revenues'])
        times.append(r['seconds']/60);gains.append(new-old);thresholds.append(old*d['plateau_threshold'])
    axes[1].plot(times,gains,color='#2764c4',label=f"Mean gain over previous {d['plateau_window']/60:g} minutes")
    axes[1].plot(times,thresholds,color='#b45532',linestyle='--',label=f"Plateau threshold: {100*d['plateau_threshold']:g}%")
    axes[1].axvline(d['minimum_seconds']/60,color='#555555',linestyle=':',label='Earliest plateau check')
    axes[1].set(ylabel='Increase in mean revenue',xlabel='Additional elapsed minutes (previous 5-minute run excluded)',ylim=(0,None),xlim=(0,max(t[-1],1)))
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.suptitle(f"20 chains · one GPU worker · {d['actual_seconds']/60:.1f} additional minutes · {d['stop_reason'].replace('_',' ')}")
    fig.savefig(out/'convergence.png',dpi=160);plt.close(fig)
    lines=['# Extended compression–release search','',f"Status: **{d['stop_reason']}**. Additional elapsed time: **{d['actual_seconds']/60:.2f} minutes**. Prior run: 5 minutes on a shared GPU; continuation: one worker on the GPU.",'',
           '| Metric | Start of continuation | Latest checkpoint |','|---|---:|---:|',
           f"| Mean best feasible revenue | {means[0]:,.2f} | {means[-1]:,.2f} |",
           f"| Best feasible revenue | {max(h[0]['best_revenues']):,.0f} | {max(d['best_revenues']):,.0f} |",
           f"| Worst chain incumbent | {min(h[0]['best_revenues']):,.0f} | {min(d['best_revenues']):,.0f} |",'',
           f"Plateau rule: after at least {d['minimum_seconds']/60:g} additional minutes, require less than {100*d['plateau_threshold']:g}% improvement in population-mean best revenue over the preceding {d['plateau_window']/60:g} minutes at two consecutive checks, one minute apart. Confirmations: {d['plateau_confirmations']}/2. This is practical stagnation under the present search, not proof of optimality.",'',
           f"Attempts: {d['attempts']:,} across {d['population']} chains; feasible trial chains: {d['feasible_trials']:,}; relaxation steps: {d['steps']:,}; rejected GPU/CPU geometry disagreements: {d['roundoff_rejections']}.",'',
           'The prior run saved incumbents, not complete working states; this extension starts from those 20 archived packings with a new proposal stream (seed 2). Selection temperature stays at the previous final value of 100. Box sizes, orientation, force, inertia, pressure, reversal, shaking, and 0.75-second episode rules are unchanged. Dedicated GPU access can increase steps per episode versus the earlier four-worker comparison. This is therefore an extension from saved incumbents, not a bitwise continuation of the original process.','',
           'All archived and current packings pass strict CPU geometry checks and archive revenue is recomputed from the source instance. No box-deletion repair is applied. New checkpoints preserve working positions/selections, best packings, histories, counters, and both Python random states. Resumption restores these at an episode boundary; wall-clock scheduling still makes exact numerical replay hardware-dependent.','',
           '![Convergence](convergence.png)','']
    if gains:lines.insert(10,f"Latest rolling-window mean gain: {gains[-1]:,.2f}; corresponding plateau threshold: {thresholds[-1]:,.2f}.")
    if d['stop_reason']=='population_mean_plateau':
        lines+=['## Completed-run interpretation','',
                f"The population mean increased by {100*(means[-1]/means[0]-1):.2f}% and the best packing by {100*(max(d['best_revenues'])/max(h[0]['best_revenues'])-1):.2f}%. The final best is {100*(1-max(d['best_revenues'])/550375):.2f}% below the published fixed-orientation reference 550,375. This is a gap to a known feasible reference, not a certified optimality gap.",'',
                'The curve has a long tail: substantial early gains are followed by small, intermittent gains. A plateau under the stated rolling-window rule does not imply that further rare improvements are impossible. In particular, the last check can pass despite a small improvement in the latest minute.','',
                '[Best packing, including full coordinates and original dimensions](best_packing.json)','']
    (out/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({'minutes':d['actual_seconds']/60,'mean':means[-1],'best':max(d['best_revenues']),'window_gain':gains[-1] if gains else None,'threshold':thresholds[-1] if thresholds else None,'status':d['stop_reason']}))

if __name__=='__main__':main()
