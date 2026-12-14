"""Strict fixed-position wall deletion from saved best geometry archives."""
import json,hashlib,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'experiments/BL40_release20_revenue'

def main():
 OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'source_snapshot.py')
 source=json.loads((ROOT/'instances/BL40.json').read_text());ids=sorted(map(int,source['items']));d=[source['items'][str(i)] for i in ids];c=source['containers']['1'];revenues=[source['revenues'][str(i)] for i in ids];assert sum(revenues)==45331 and all(v>0 for v in revenues)
 bks_hash=hashlib.sha256((ROOT/'instances/BL40.bks.json').read_bytes()).hexdigest();rows=[];seeds=[];winners=[];hashes={}
 groups=[(mode,ROOT/'experiments/BL40_release20_300s'/mode) for mode in ['independent20','compact20','released20']]
 groups.append(('block_1800s_reference',ROOT/'experiments/BL40_relations_block_1800s'))
 for mode,directory in groups:
  for seed in range(1,5):
   path=directory/f'seed{seed}.json';hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest();s=json.loads(path.read_text());assert s['ids']==ids
   records=[]
   for chain,b in enumerate(s['best']):
    p=b['positions'];assert len(p)==40 and all(len(v)==3 and all(isinstance(x,int) and x>=0 for x in v) for v in p)
    # Audit original no-overlap claim independently of relation evaluator.
    assert all(any(p[i][a]+d[i][a]<=p[j][a] or p[j][a]+d[j][a]<=p[i][a] for a in range(3)) for i in range(40) for j in range(i))
    kept=[i for i in range(40) if all(p[i][a]+d[i][a]<=c[a] for a in range(3))];dropped=[i for i in range(40) if i not in kept]
    value=sum(revenues[i] for i in kept)
    assert all(all(0<=p[i][a] and p[i][a]+d[i][a]<=c[a] for a in range(3)) for i in kept)
    assert all(any(p[i][a]+d[i][a]<=p[j][a] or p[j][a]+d[j][a]<=p[i][a] for a in range(3)) for i in kept for j in kept if i<j)
    record={'mode':mode,'seed':seed,'chain':chain,'revenue':value,'gap_percent':100*(45331-value)/45331,'box_count':len(kept),'removed_ids':[ids[i] for i in dropped],'removed_revenue':sum(revenues[i] for i in dropped),'extent_excess':b['overflow'],'kept_ids':[ids[i] for i in kept]}
    assert value+record['removed_revenue']==45331;records.append(record);rows.append(record)
   best=max(records,key=lambda r:r['revenue']);geometry=min(records,key=lambda r:r['extent_excess'])
   seeds.append({'mode':mode,'seed':seed,'best_revenue':best['revenue'],'best_chain':best['chain'],'box_count':best['box_count'],'gap_percent':best['gap_percent'],'median_revenue':float(np.median([r['revenue'] for r in records])),'mean_revenue':float(np.mean([r['revenue'] for r in records])),'geometric_winner_revenue':geometry['revenue'],'geometric_winner_chain':geometry['chain']})
   b=s['best'][best['chain']];kept=set(best['kept_ids'])
   winners.append({**best,'packing':[{'customer':i,'position':b['positions'][k],'dims':d[k],'revenue':revenues[k]} for k,i in enumerate(ids) if i in kept]})
 summary=[]
 for mode,_ in groups:
  rr=[r for r in rows if r['mode']==mode];ss=[r for r in seeds if r['mode']==mode];best=max(rr,key=lambda r:r['revenue'])
  summary.append({'mode':mode,'mean_seed_best':float(np.mean([r['best_revenue'] for r in ss])),'best_revenue':best['revenue'],'best_gap_percent':best['gap_percent'],'mean_seed_median':float(np.mean([r['median_revenue'] for r in ss])),'best_boxes':best['box_count'],'best_seed':best['seed'],'best_chain':best['chain'],'removed_ids':best['removed_ids']})
 (OUT/'summary.json').write_text(json.dumps({'summary':summary,'seeds':seeds,'archives':rows},indent=2));(OUT/'feasible_packings.json').write_text(json.dumps(winners,indent=2))
 fig,ax=plt.subplots(figsize=(10,4.7))
 labels=['Independent','Original transfer','Transfer + repair','Block moves, 1800s\n(reference)']
 for j,(mode,_) in enumerate(groups):
  ss=[r for r in seeds if r['mode']==mode];ax.scatter([j]*4,[r['best_revenue'] for r in ss],s=45,label=labels[j]);ax.plot([j-.18,j+.18],[summary[j]['mean_seed_best']]*2,color='black',lw=2)
 ax.axhline(45331,color='black',ls='--',label='Certified optimum 45,331');ax.set(xticks=range(4),xticklabels=labels,ylabel='Feasible revenue after wall deletion',title='BL40: best extracted archive per seed · black bars = seed mean');ax.grid(axis='y',alpha=.25);ax.legend(fontsize=8,loc='lower left');fig.tight_layout();fig.savefig(OUT/'revenue_comparison.png',dpi=160);plt.close(fig)
 report='''# BL40 revenue after removing out-of-container boxes

Primary comparison: the latest outside-group repair experiment, three methods,
four seeds, 20 candidate archives per seed, 300 seconds. Additional reference:
the earlier block-move 1800-second experiment, with a different budget/schedule.

For each saved best geometry archive, remove every box crossing any container
wall; retain every fully contained box at its exact saved coordinates. No clipping,
translation, repositioning, rotations, reinsertion or additional search. Touching
walls is allowed. Every original layout is non-overlapping; all retained boxes
are inside and independently verified pairwise disjoint. All revenues are positive,
so retaining all contained boxes maximizes revenue under this fixed-position
extraction rule. This is not an optimal subset with repositioning allowed.

Files save per-candidate best geometric archives, not terminal live coordinates
or all past packings. Thus these revenues are post-hoc extraction results, not
a revenue objective optimized during search. Rank all 20 final archives by
extracted revenue; also report the geometric winner's revenue separately.

| Method | Mean seed-best revenue | Best revenue | Best gap to 45,331 | Best retained boxes | Mean seed-median revenue |
|---|---:|---:|---:|---:|---:|
'''
 for r in summary:report+=f"| {r['mode']} | {r['mean_seed_best']:.2f} | {r['best_revenue']} | {r['best_gap_percent']:.2f}% | {r['best_boxes']} | {r['mean_seed_median']:.2f} |\n"
 report+='\n| Method | Seed | Best extracted revenue | Retained boxes | Revenue of minimum-excess archive |\n|---|---:|---:|---:|---:|\n'
 for r in seeds:report+=f"| {r['mode']} | {r['seed']} | {r['best_revenue']} | {r['box_count']} | {r['geometric_winner_revenue']} |\n"
 report+='\nAll 320 extractions independently audited. Feasible packings for each seed winner are in feasible_packings.json; detailed removed IDs/revenue for every archive are in summary.json. The global BL40 BKS is unchanged.\n'
 (OUT/'REPORT.md').write_text(report);assert bks_hash==hashlib.sha256((ROOT/'instances/BL40.bks.json').read_bytes()).hexdigest()
 (OUT/'verification.json').write_text(json.dumps({'audited':len(rows),'bks_unchanged':True,'source_hashes':hashes},indent=2));print(report)
if __name__=='__main__':main()
