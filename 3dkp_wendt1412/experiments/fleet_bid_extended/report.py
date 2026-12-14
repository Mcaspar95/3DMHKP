from experiment import *
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
names=['fixed_exact','fixed_ann','FCFS','pricing','original','round1','round2','round3'];summary={};arrays={};streams=np.load(OUT/'test_streams.npy');fixed=[json.loads((OUT/f'fixed_{a}.json').read_text()) for a in 'abcde'];audited=0
for H in (50,100):
 arrays[str(H)]={};net=sum(np.array(f[str(H)]['net']) for f in fixed);gross=sum(np.array(f[str(H)]['revenue']) for f in fixed);arrays[str(H)]['fixed_exact']=dict(net=net,revenue=gross,routing=gross-net)
 for name in names[1:]:
  records=json.loads((OUT/f'test_{name}_{H}.json').read_text());assert len(records)==500
  arrays[str(H)][name]={key:np.array([r[key] for r in records]) for key in ('net','revenue','routing')}
  for s,r in enumerate(records):
   assert r['stream']==s and not r['unknown'];accepted=[int(i) for i,g in zip(streams[s,:H],r['decisions']) if g>=0];assert Counter(accepted)==Counter(i for load_ in r['loads'] for i in load_);route=0
   for g,load_ in enumerate(r['loads']):
    assert Counter(load_)==Counter(int(i) for i,j in zip(streams[s,:H],r['decisions']) if j==g);assert sum(p.weight[i] for i in load_)<=160;shape=tuple(sum(p.group[i]==j for i in load_) for j in range(p.G));assert p.cert.get(shape) is True;route+=env.route(tuple(sorted(set(load_))))
   assert route==r['routing'];assert sum(p.rev[i] for i in accepted)==r['revenue'];assert r['net']==r['revenue']-route;audited+=1
 summary[str(H)]={}
 for name,d in arrays[str(H)].items():
  r={key:float(v.mean()) for key,v in d.items()};r['paired']={}
  for ref in ('original','pricing','FCFS','fixed_exact'):
   diff=d['net']-arrays[str(H)][ref]['net'];se=diff.std(ddof=1)/np.sqrt(500);r['paired'][ref]=dict(gain=float(diff.mean()),ci95=[float(diff.mean()-1.96*se),float(diff.mean()+1.96*se)])
  summary[str(H)][name]=r
sel=json.loads((OUT/'selections.json').read_text());data={str(r):json.loads((OUT/f'round{r}'/'data_summary.json').read_text()) for r in (1,2,3)}
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
for ax,H in zip(axs,(50,100)):
 x=np.arange(4);methods=['original','round1','round2','round3'];mean=[summary[str(H)][n]['net'] for n in methods];se=[arrays[str(H)][n]['net'].std(ddof=1)/np.sqrt(500) for n in methods];ax.errorbar(x,mean,yerr=1.96*np.array(se),fmt='o-',capsize=3,label='Fleet bidding ANN')
 for n,color in [('pricing','tab:orange'),('fixed_exact','tab:green'),('FCFS','tab:gray')]:ax.axhline(summary[str(H)][n]['net'],color=color,ls='--',label=n)
 ax.set(title=f'{H} requests',xticks=x,xticklabels=['Original','Round 1','Round 2','Round 3'],ylabel='Mean net profit');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Expanded fleet training: 500 fresh shared test streams\nMarginal 95% error bars; paired comparisons in report');fig.tight_layout();fig.savefig(OUT/'training_comparison.png',dpi=170);plt.close(fig)
lines=['# Expanded cooperative fleet-bid training','','## Investment and method','','- Previous pilot retained unchanged. Same five trucks, 50 customer pool, irrevocable assignment and shared 64/32 bid ANN with fleet context. Initialize from its validation-selected fleet_100 model.', '- Three policy-improvement rounds, each with 3,000 newly sampled fleet contexts and 16 common future streams for reject versus every feasible truck assignment. This is 15× as many contexts and 4× as many futures per context across the run, compared with the original 600-context, four-future pilot.', '- Prefixes mix the incumbent policy (70%), pooled pricing (20%) and FCFS (10%). Continuations follow the incumbent; labels measure its marginal fleet continuation value, not the unknown optimal value. No fleet SDP supervision.', '- Each round warm-starts from the incumbent, preserves its function while changing feature normalization, then trains up to 4,000 epochs. Learning rate decays from 0.0003 to 0.0001 to 0.00003. Weight regularization 1e-5; no architectural change. Targets are regenerated under the current incumbent, rather than mixing stale policy-value labels.', '- Checkpoints 100/500/1,000/2,000/4,000 compete with the incumbent on 200 independent validation streams at both horizons. Select by their average net profit. Final test is 500 separate new streams, not used for selection.', '- Four workers. Newly encountered packing patterns are checked with SCIP at 10/60/300-second tiers. Contexts and episodes querying new patterns are replayed after certification. Unknown is never treated as a proved infeasibility.', '- Training rollout terminal routes use the existing insertion + 2-opt heuristic. Final routing costs and last-arrival choices use exact routing. As before, this is fitted cooperative bidding-policy iteration, not a convergence-guaranteed MARL method.','','## Training data and selected checkpoints','','| Round | Contexts | Assignment labels | Paired target SE, mean | Selected checkpoint |','|---|---:|---:|---:|---|']
for r in (1,2,3):
 d=data[str(r)];lines.append(f"| {r} | {d['contexts']} | {d['rows']} | {d['mean_paired_se']:.2f} | {sel[str(r)]['selected']} |")
lines+=['','## Final independent test','','| Policy | H50 revenue | H50 routing | H50 net | H100 revenue | H100 routing | H100 net |','|---|---:|---:|---:|---:|---:|---:|']
for name in names:lines.append('| '+name+' | '+' | '.join(f"{summary[str(H)][name][key]:.2f}" for H in (50,100) for key in ('revenue','routing','net'))+' |')
lines+=['','## Paired changes from original fleet ANN','','| Horizon | Round | Net gain | Paired 95% CI |','|---|---|---:|---|']
for H in (50,100):
 for name in ('round1','round2','round3'):
  r=summary[str(H)][name]['paired']['original'];lo,hi=r['ci95'];lines.append(f"| {H} | {name} | {r['gain']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
lines+=['','## Round 3 versus baselines','','| Horizon | Baseline | Net gain | Paired 95% CI |','|---|---|---:|---|']
for H in (50,100):
 for ref in ('pricing','FCFS','fixed_exact'):
  r=summary[str(H)]['round3']['paired'][ref];lo,hi=r['ci95'];lines.append(f"| {H} | {ref} | {r['gain']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
geo=json.loads((OUT/'geometry.json').read_text()) if (OUT/'geometry.json').exists() else [];proofs=0
for r in geo:
 if r['verdict']!='FEASIBLE':continue
 witness=json.loads(Path(r['proof']).read_text())['placements'];expected=[]
 for dims,n in zip(p.shapes,r['counts']):expected.extend([tuple(dims)]*n)
 assert len(witness)==len(expected)
 for box in witness:assert tuple(sorted(box['dims']))==expected[box['id']-1];assert all(0<=v and v+d<=cap for v,d,cap in zip(box['position'],box['dims'],(28,18,12)))
 for j,box in enumerate(witness):
  for other in witness[:j]:assert any(box['position'][d]+box['dims'][d]<=other['position'][d] or other['position'][d]+other['dims'][d]<=box['position'][d] for d in range(3))
 proofs+=1
checks=dict(audited_episodes=audited,extra_geometry=len(geo),new_feasible_witnesses_verified=proofs,unresolved_geometry=sum(r['verdict']=='UNKNOWN' for r in geo));lines+=['','## Verification','',json.dumps(checks), '', 'Exact fixed-partition empty values: '+str({H:sum(f['root_values'][str(H)] for f in fixed) for H in (50,100)})+'.']
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'verification.json').write_text(json.dumps(checks,indent=2));(OUT/'RESULTS.md').write_text('\n'.join(lines));print('\n'.join(lines[12:]))
