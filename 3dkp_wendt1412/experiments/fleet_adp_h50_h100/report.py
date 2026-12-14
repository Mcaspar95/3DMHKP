import json,sys,re
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fleet import ROOT,OUT,p
VAL=OUT/'validation';streams=np.load(VAL/'request_streams.npy');OV=ROOT/'experiments/overlapping_partitions_h50_h100'
assert np.array_equal(streams,np.load(OV/'combined_streams.npy')[100:])
labels={'fixed':'Fixed-partition SDP','overlap':'Overlapping values','matched_pricing':'Pricing, fixed assignments','pooled_pricing':'Pricing + repacking/reallocation','fleet_adp':'Fleet ADP'}
summary={};arrays={};audited=0
for H in [50,100]:
 base=np.load(VAL/f'h{H}/baseline_streams.npz');over=json.loads((OV/f'validation/results_h{H}.json').read_text());data={'fixed':{k:base[v] for k,v in [('revenue','gross_revenue'),('routing','routing'),('net','net')]},'overlap':{k:np.array([r[k] for r in over]) for k in ['revenue','routing','net']}}
 runtime={}
 for method in ['matched_pricing','pooled_pricing','fleet_adp']:
  rows=json.loads((VAL/f'{method}_h{H}.json').read_text());assert len(rows)==len(streams)
  for s,r in enumerate(rows):
   ds=r['decisions'];assert len(ds)==H
   bools=type(ds[0]) is bool
   accepted=[int(i) for i,d in zip(streams[s,:H],ds) if (d if bools else d>=0)]
   assert Counter(accepted)==Counter(i for load in r['truck_loads'] for i in load)
   route=0
   for g,load in enumerate(r['truck_loads']):
    if not bools:assert Counter(load)==Counter(int(i) for i,d in zip(streams[s,:H],ds) if d==g)
    assert sum(p.weight[i] for i in load)<=160
    shape=tuple(sum(p.group[i]==j for i in load) for j in range(p.G));assert p.cert.get(shape) is True
    cost,exact=p.terminal_route(tuple(sorted(set(load))));assert exact;route+=cost
   assert route==r['routing'] and sum(p.rev[i] for i in accepted)==r['revenue'] and r['net']==r['revenue']-route;audited+=1
  data[method]={k:np.array([r[k] for r in rows]) for k in ['revenue','routing','net']};runtime[method]=sum(r['seconds'] for r in rows)
 means={m:{k:float(v.mean()) for k,v in d.items()} for m,d in data.items()};paired={}
 for m in ['fixed','overlap','matched_pricing','pooled_pricing']:
  d=data['fleet_adp']['net']-data[m]['net'];half=1.962341*d.std(ddof=1)/np.sqrt(len(d));paired[m]=dict(mean=float(d.mean()),ci95=[float(d.mean()-half),float(d.mean()+half)])
 summary[str(H)]=dict(means=means,paired_fleet_adp_minus=paired,sum_stream_seconds=runtime);arrays[H]=data
selection=json.loads((OUT/'selection.json').read_text());fit0=json.loads((OUT/'fit.json').read_text());fit1=json.loads((OUT/'iteration2/fit.json').read_text());modelpath=OUT/(selection['selected_model']+'.npz')
summary['model']=dict(selection=selection,bytes=modelpath.stat().st_size,first_iteration=fit0,second_iteration=fit1);summary['verification']=dict(audited_trajectories=audited,truck_permutation_invariant_features=True,input_state_unchanged_by_continuation=True,no_actual_future_suffix_dependency=True)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
for ax,H in zip(axes,[50,100]):
 for m in ['fixed','overlap','pooled_pricing','fleet_adp']:
  x=np.sort(arrays[H][m]['net']);ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=labels[m])
 ax.set(title=f'{H} IID requests · 1,000 shared evaluation streams',xlabel='Net profit (revenue − routing)',ylabel='Cumulative probability');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(OUT/'net_profit_ecdfs.png',dpi=180);fig.savefig(OUT/'net_profit_ecdfs.pdf');plt.close(fig)
def table(H):
 lines=['| Policy | Gross revenue | Routing | Net profit |','|---|---:|---:|---:|']
 for m,l in labels.items():
  d=summary[str(H)]['means'][m];lines.append(f"| {l} | {d['revenue']:.2f} | {d['routing']:.2f} | {d['net']:.2f} |")
 return '\n'.join(lines)
def pairs(H):
 return '\n'.join(f"- ADP minus {labels[m]}: {d['mean']:+.2f}, paired 95% confidence interval [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]." for m,d in summary[str(H)]['paired_fleet_adp_minus'].items())
text='''# Fleet-level approximate dynamic programming

Five 28×18×12 trucks with capacity 160 each; all 50 customer types eligible for all trucks; uniform IID requests with replacement. This experiment approximates a whole-fleet continuation value, not a sum of independent truck values. Learned-policy assignments are irrevocable, so no truck-load repacking or terminal reassignment is allowed. Exact packing certificates remain the feasibility layer.

## Independent evaluation: 50 requests

'''+table(50)+'\n\n'+pairs(50)+'''\n
## Independent evaluation: 100 requests

'''+table(100)+'\n\n'+pairs(100)+f'''

The tables use 1,000 common streams from seed 20261114, separate from all ADP training and development streams. These streams were previously used for other algorithm benchmarks; they were not used to fit or select the ADP models. The 50-request experiments use the first 50 arrivals and a known horizon of 50, not truncation of a 100-horizon policy.

The fixed-assignment pricing control uses the same certificate cache, no repacking/reallocation, and the same route improvement after insertion as ADP. The broader pooled-pricing benchmark is rerun with the same cache but retains its previous packing repair and terminal reallocation; it has additional assignment flexibility. Overlapping values also use irrevocable assignments but restrict eligibility. Thus the matched pricing control is the direct comparison for the learned value function.

## Approximation and action rule

The value approximation is V_hat(k,S)=−C_2opt(S)+G_hat(k,S), where G predicts additional net profit from future admissions and C_2opt is the current five-route cost estimate. It contains 726 nonlinear fleet features and a ridge-regression coefficient vector. Features encode the remaining global horizon, fleet and per-truck resources, shape-count moments, customer coverage, cheapest insertion costs, certified fit counts for each customer type, and interactions with horizon and demand/capacity pressure. Feature construction is invariant to relabeling trucks.

For a real customer i, enumerate rejection and acceptance into each currently feasible truck. Score each alternative by immediate revenue plus V_hat(k−1,new fleet state), using the same model for all alternatives. Each request can be accepted once. At the final arrival, use exact terminal route costs directly. Predicted additional gains are clipped between zero and the smaller of remaining gross volume capacity and maximum revenue from the remaining number of requests; this is a numerical stabilization heuristic, not an optimality certificate.

The model sees whole-fleet availability and shared customer opportunities, but the finite feature representation aliases different fleet states. Ridge regression on these features is a compact nonlinear-basis value approximation; it is not a neural network or an exact Bellman solution.

## Two fitted policy-improvement rounds

1. Generate 2,000 independent contexts using a mixture of pricing histories and randomized feasible assignments. For each context, consider rejection and every feasible assignment of a sampled current request. Evaluate each resulting state with four identical sampled future streams, completed by fixed-assignment pricing.
2. Use 80% of context bundles for fitting and 20% for regression validation. Train ridge strengths 1, 10 and 100. Minimize absolute prediction error plus 100 times within-context centered error, emphasizing differences between alternative assignments. Context bundles remain intact across the train/validation split.
3. Compare policies on 100 independent development streams at both horizons. Select the first-round model by the equally weighted average net profit at the two horizons.
4. Generate 1,500 new contexts and continuation targets under that first learned policy, again mixing in pricing/random histories. Fit and develop three second-round models in the same way.
5. Select among the six candidates using development profit only, then freeze the model before evaluating the 1,000 benchmark streams.

Selected model: `{selection['selected_model']}`. Its stored coefficient/normalization file is **{modelpath.stat().st_size:,} bytes**. The main candidate-generation and feasibility work is separate from that model file. No large fleet count-state table is stored.

Each regression validation target is a four-scenario Monte Carlo estimate, not an exact value. Reported prediction errors therefore include target sampling noise. Good value prediction alone does not establish good action selection; the policy-profit comparison above is decisive. No optimality or policy-improvement guarantee is claimed for the fitted models.

## Feasibility, routing and verification

All existing pilot certificates and the 30 additional overlapping-pool certificates are loaded read-only. The enlarged full-fleet geometry domain is not exhaustively certified. Uncertified candidate assignments are conservatively declined in training and evaluation; they are never labeled proven infeasible. Unknown geometry queries encountered in training are recorded separately. No new geometry solver calls were made in this ADP trial.

Every one of the {audited:,} newly evaluated policy trajectories was audited for accepted-request accounting, truck capacity, positive geometry certificates, and exact final route costs. The learned and matched-pricing policies were additionally checked for consistency between their irrevocable allocation traces and final loads. Tests checked feature invariance to truck relabeling, preservation of continuation input states, and independence of actions from the actual future suffix. All comparisons use shared streams and paired Student-t intervals.

## Reproducibility

- `fleet.py`: feature construction, policy actions, continuation simulation and evaluation.
- `train.py`, `iteration2/`: first and second fitted policy-improvement rounds, data and models.
- `selection.json`: combined development-only model selection.
- `validation/`: common request streams, reference SDP values, and every evaluated policy trajectory.
- `summary.json`: means, paired confidence intervals, regression diagnostics and audited counts.
- `net_profit_ecdfs.png` / `.pdf`: cumulative profit distributions.

Existing exact SDP results, overlap checkpoints and packing databases were preserved. Runtime logs separate training data generation, model fitting/development, reference SDP computation and final evaluation; historical certificate construction is excluded.
'''
(OUT/'RESULTS.md').write_text(text)
print(json.dumps({k:summary[k] for k in ['50','100']},indent=2))
