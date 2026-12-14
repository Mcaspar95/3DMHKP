import sys,json,math,subprocess,functools,os
from pathlib import Path
import numpy as np
R=Path('/Users/admin/python/3dkp_cvrp');O=Path(__file__).resolve().parent;S=R/'experiments/sdp_length28_scip_h100_20261112'
sys.path[:0]=[str(R),str(S)]
from instance_io import load_instance
from rolling_dp import RollingDP
results={}
for a in 'abcde':
 ins=load_instance(R/f'instances/TRP/E-n51-28-{a}.json');ids=sorted(ins['items']);dp=RollingDP(ins,S/'certified_packing.sqlite')
 counts=np.stack([((dp.codes//s)%(n+1)).astype(np.int64) for s,n in zip(dp.strides,dp.limits)],axis=1)
 eligible=np.all(counts<=1,axis=1);assert np.all(dp.status[eligible]!=0)
 profit=counts@dp.revenues+dp.lo;idx=np.flatnonzero(eligible&(dp.status==1));best=int(idx[np.argmax(profit[idx])]);chosen=[i for i,n in zip(ids,counts[best]) if n]
 @functools.lru_cache(None)
 def path(mask,last):
  prev=mask^(1<<last)
  if not prev:return (int(ins['costs'][0,chosen[last]]),[0,chosen[last]])
  candidates=[]
  for j in range(len(chosen)):
   if prev&(1<<j):
    cost,route=path(prev,j);candidates.append((cost+int(ins['costs'][chosen[j],chosen[last]]),route+[chosen[last]]))
  return min(candidates)
 mask=(1<<len(chosen))-1
 cost,route=min((path(mask,j)[0]+int(ins['costs'][chosen[j],0]),path(mask,j)[1]+[0]) for j in range(len(chosen)))
 assert cost==int(-dp.lo[best])
 raw=json.loads((R/f'instances/TRP/E-n51-28-{a}.json').read_text());raw['items']={str(i):raw['items'][str(i)] for i in chosen};raw['weights']={str(i):raw['weights'][str(i)] for i in chosen}
 packinput=O/f'{a}_packing_input.json';packinput.write_text(json.dumps(raw,indent=2))
 packoutput=O/f'{a}_packing.json'
 if not packoutput.exists():
  subprocess.run([str(R/'.venv-scip/bin/python'),str(S/'scip_packing.py'),str(packinput),'--formulation','placements','--seconds','60','--output',str(packoutput)],check=True,stdout=subprocess.DEVNULL)
 pack=json.loads(packoutput.read_text());assert pack['verdict']=='FEASIBLE'
 # Independently validate box identities, rotations, containment and non-overlap.
 ps=pack['placements'];assert sorted(p['id'] for p in ps)==chosen
 for p in ps:
  assert sorted(p['dims'])==sorted(ins['items'][p['id']])
  assert all(0<=x and x+d<=c for x,d,c in zip(p['position'],p['dims'],dp.container))
 for j,p in enumerate(ps):
  for q in ps[:j]:assert any(p['position'][k]+p['dims'][k]<=q['position'][k] or q['position'][k]+q['dims'][k]<=p['position'][k] for k in range(3))
 revenue=int(sum(ins['revenues'][i] for i in chosen));weight=sum(ins['weights'][i] for i in chosen);assert weight<=ins['weight_capacity']
 results[a]=dict(instance=ins['name'],customers=ids,accepted=chosen,omitted=sorted(set(ids)-set(chosen)),route=route,route_cost=cost,revenue=revenue,net_profit=revenue-cost,weight=weight,capacity=ins['weight_capacity'],container=list(dp.container),volume=sum(math.prod(ins['items'][i]) for i in chosen),placements=ps,coords=ins['coords'],optimal=True,method='Exhaustive 0/1 customer subsets; certified complete packing cache; exact Held-Karp route costs',tied_optimal_subsets=int(np.sum(profit[idx]==profit[best])))
 (O/'solutions.json').write_text(json.dumps(results,indent=2)+'\n');print(a,chosen,'omit',results[a]['omitted'],'profit',revenue-cost,'route',route,flush=True)

os.environ['MPLCONFIGDIR']=str(O/'matplotlib_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection,Line3DCollection
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
colors=['#0072B2','#D55E00','#009E73','#B65C98','#6A51A3']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'svg.fonttype':'none'})
fig=plt.figure(figsize=(20,17));gs=fig.add_gridspec(5,2,width_ratios=[1.15,1],left=.045,right=.98,bottom=.065,top=.90,wspace=.08,hspace=.23)
ax=fig.add_subplot(gs[:,0]);ax.set_aspect('equal');ax.grid(alpha=.17);ax.set_xlabel('x');ax.set_ylabel('y');ax.set_title('Five optimal tours · fixed customer allocations',pad=18,fontweight='bold')
def faces(p,d):
 x,y,z=p;dx,dy,dz=d
 v=np.array([[x,y,z],[x+dx,y,z],[x+dx,y+dy,z],[x,y+dy,z],[x,y,z+dz],[x+dx,y,z+dz],[x+dx,y+dy,z+dz],[x,y+dy,z+dz]])
 return v,[[v[k] for k in inds] for inds in [[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]]
for row,(a,color) in enumerate(zip('abcde',colors)):
 r=results[a];coord=r['coords'];xy=np.array([coord[i] for i in r['route']]);ax.plot(xy[:,0],xy[:,1],color=color,lw=2.1,zorder=2)
 for u,v in zip(xy[:-1],xy[1:]):
  start=u+.48*(v-u);end=u+.58*(v-u);ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color=color,lw=1.6),zorder=3)
 for i in r['customers']:
  x,y=coord[i];accepted=i in r['accepted']
  ax.scatter(x,y,s=58 if accepted else 85,marker='o' if accepted else 'x',color=color,zorder=4,linewidths=1.6)
  ax.annotate(str(i),(x,y),xytext=(5,5),textcoords='offset points',fontsize=10,color=color,fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.7,pad=.3))
 pax=fig.add_subplot(gs[row,1],projection='3d');C=r['container'];cell=gs[row,1].get_position(fig);pax.set_position([.755,cell.y0+.012,.22,cell.height-.012])
 for j,p in enumerate(r['placements']):
  v,fs=faces(p['position'],p['dims']);base=np.array(to_rgb(color));shade=.12+.48*((j*3)%7)/6;fc=base*(1-shade)+shade
  pax.add_collection3d(Poly3DCollection(fs,facecolors=fc,edgecolors='#263238',linewidths=.65,alpha=.96))
  center=np.array(p['position'])+np.array(p['dims'])/2;center[2]=p['position'][2]+p['dims'][2]+.12
  pax.text(*center,str(p['id']),ha='center',va='center',fontsize=9,fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=.7),zorder=20)
 v,_=faces([0,0,0],C);edges=[(i,j) for i in range(8) for j in range(i) if np.sum(v[i]!=v[j])==1]
 pax.add_collection3d(Line3DCollection([[v[i],v[j]] for i,j in edges],colors='#59636D',linewidths=.8,linestyles='dashed'))
 pax.set(xlim=(0,C[0]),ylim=(0,C[1]),zlim=(0,C[2]));pax.set_box_aspect(C,zoom=1.05);pax.view_init(elev=24,azim=-56)
 pax.set_xticks([0,14,28]);pax.set_yticks([0,9,18]);pax.set_zticks([0,12]);pax.tick_params(labelsize=8,pad=0)
 # Keep all route and load text on separate lines beside each corresponding packing.
 fig.text(.56,cell.y1-.018,f'{a.upper()}  |  Profit {r["net_profit"]:,}',color=color,fontsize=14,fontweight='bold')
 fig.text(.56,cell.y1-.044,f'Revenue {r["revenue"]:,} − route {r["route_cost"]}\nWeight {r["weight"]:g}/{r["capacity"]:g} · {len(r["accepted"])}/{len(r["customers"])} served\nVolume {r["volume"]/math.prod(C):.1%}\nOmitted: '+(', '.join(map(str,r['omitted'])) or 'none'),fontsize=11,linespacing=1.6,va='top')
 route=' → '.join(map(str,r['route']));fig.text(.56,cell.y0+.002,route,fontsize=9,color=color)
depot=results['a']['coords'][0];ax.scatter(*depot,marker='s',color='black',s=110,zorder=8);ax.annotate('Depot 0',depot,xytext=(-8,-20),textcoords='offset points',fontweight='bold',ha='right')
ax.margins(.09)
ax.legend(handles=[Line2D([0],[0],color=c,lw=2,label=f'Tour {a.upper()}') for a,c in zip('abcde',colors)]+[Line2D([0],[0],marker='x',ls='',color='#555',label='Omitted customer')],loc='upper center',bbox_to_anchor=(.5,-.065),framealpha=.95,ncol=3,fontsize=11)
total=sum(r['net_profit'] for r in results.values());served=sum(len(r['accepted']) for r in results.values());rev=sum(r['revenue'] for r in results.values());cost=sum(r['route_cost'] for r in results.values())
fig.suptitle('Static ex-post optima · E-n51-28 a–e',fontsize=24,fontweight='bold',y=.97)
fig.text(.5,.935,f'Each customer requests once · {served}/50 served · Total profit {total:,} = revenue {rev:,} − routing {cost}',ha='center',fontsize=15)
fig.text(.5,.025,'Containers 28 × 18 × 12 · Rotations and repacking allowed · Packing labels are customer IDs\nOptimal within the five fixed allocations; customers cannot transfer between tours.',ha='center',fontsize=12,color='#46535f',linespacing=1.6)
for ext in ['png','pdf','svg']:fig.savefig(O/f'static_tours_packings.{ext}',dpi=160,facecolor='white')
plt.close(fig)
print('DONE total',total,flush=True)
