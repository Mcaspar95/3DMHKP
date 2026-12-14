"""Independent exact DFJ solve with unrounded Euclidean coefficients."""
import json,math,time
from pathlib import Path
from pyscipopt import Model,quicksum
R=Path(__file__).resolve().parent
lines=(R/'eil51.tsp').read_text().split('NODE_COORD_SECTION')[1].split('EOF')[0]
xy=[tuple(map(float,l.split()[1:])) for l in lines.splitlines() if l.strip()]
m=Model('eil51_float');m.hideOutput();m.setRealParam('numerics/feastol',1e-9);m.setIntParam('parallel/maxnthreads',1)
edges={(i,j):m.addVar(vtype='B',obj=math.dist(xy[i],xy[j])) for i in range(51) for j in range(i+1,51)}
for i in range(51):m.addCons(quicksum(v for (a,b),v in edges.items() if i in (a,b))==2)
start=time.time();cuts=0;rounds=[]
while True:
    m.optimize();assert m.getStatus()=='optimal',m.getStatus()
    chosen=[e for e,v in edges.items() if m.getVal(v)>.5];adj={i:[] for i in range(51)}
    for i,j in chosen:adj[i].append(j);adj[j].append(i)
    unseen=set(range(51));components=[]
    while unseen:
        stack=[unseen.pop()];c=[]
        while stack:
            i=stack.pop();c.append(i)
            for j in adj[i]:
                if j in unseen:unseen.remove(j);stack.append(j)
        components.append(c)
    rounds.append(dict(bound=m.getDualbound(),objective=m.getObjVal(),subtours=len(components)))
    print(rounds[-1],flush=True)
    if len(components)==1:break
    m.freeTransform()
    for c in components:
        s=set(c);m.addCons(quicksum(v for (a,b),v in edges.items() if a in s and b in s)<=len(c)-1);cuts+=1
p=[0];prev=-1
while len(p)<51:
    nxt=next(j for j in adj[p[-1]] if j!=prev);prev=p[-1];p.append(nxt)
assert len(set(p))==51
cost=sum(math.dist(xy[a],xy[b]) for a,b in zip(p,p[1:]+p[:1]))
record=dict(status='optimal',distance='unrounded float64 Euclidean',length=cost,dual_bound=m.getDualbound(),tour=p,
    absolute_gap=cost-m.getDualbound(),cuts=cuts,seconds=time.time()-start,rounds=rounds,solver='SCIP via PySCIPOpt',feasibility_tolerance=1e-9)
(R/'optimum.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
