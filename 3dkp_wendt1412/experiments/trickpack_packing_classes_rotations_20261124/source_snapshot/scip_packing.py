"""Direct all-boxes orthogonal packing models for SCIP; no routing or Benders."""
from itertools import permutations,combinations,product
from collections import Counter
import math,time,json
from pyscipopt import Model,quicksum

def orientations(shape,C,rotate):
 return sorted({tuple(d) for d in (permutations(shape) if rotate else [shape]) if all(d[a]<=C[a] for a in range(3))})

def validate(items,C,placements,rotate=True):
 assert {p['id'] for p in placements}==set(items) and len(placements)==len(items)
 for p in placements:
  assert (sorted(p['dims'])==sorted(items[p['id']])) if rotate else (tuple(p['dims'])==tuple(items[p['id']]))
  assert all(isinstance(v,int) for v in p['position']+p['dims'])
  assert all(0<=x and x+d<=c for x,d,c in zip(p['position'],p['dims'],C))
 for a,b in combinations(placements,2):assert any(a['position'][k]+a['dims'][k]<=b['position'][k] or b['position'][k]+b['dims'][k]<=a['position'][k] for k in range(3))

def build(items,C,formulation='position',rotate=True,fixed=None):
 m=Model('all_boxes_'+formulation);m.setIntParam('parallel/maxnthreads',1);m.setIntParam('lp/threads',1);m.setIntParam('randomization/randomseedshift',0)
 ids=sorted(items);extract=None
 if formulation=='position':
  pos={};dim={};rot={};choices={}
  for i in ids:
   choices[i]=orientations(items[i],C,rotate)
   if not choices[i]:m.addCons(quicksum([])>=1);continue
   rot[i]=[m.addVar(vtype='B',name=f'r{i}_{j}') for j in range(len(choices[i]))];m.addCons(quicksum(rot[i])==1)
   dim[i]=[quicksum(d[a]*v for d,v in zip(choices[i],rot[i])) for a in range(3)]
   pos[i]=[m.addVar(vtype='I',lb=0,ub=C[a]-min(d[a] for d in choices[i]),name=f'p{i}_{a}') for a in range(3)]
   for a in range(3):m.addCons(pos[i][a]+dim[i][a]<=C[a])
  if len(pos)==len(ids):
   for i,j in combinations(ids,2):
    sep=[]
    for a in range(3):
     for left,right in [(i,j),(j,i)]:
      b=m.addVar(vtype='B',name=f's{left}_{right}_{a}');sep.append(b)
      # Container-specific tight M, plus native indicator propagation.
      m.addCons(pos[left][a]+dim[left][a]<=pos[right][a]+C[a]*(1-b))
      m.addConsIndicator(pos[left][a]+dim[left][a]-pos[right][a]<=0,binvar=b)
    m.addCons(quicksum(sep)>=1)
    key=lambda k:tuple(sorted(items[k])) if rotate else tuple(items[k])
    if fixed is None and key(i)==key(j):
     a=(C[1]+1)*(C[2]+1);b=C[2]+1
     m.addCons(a*pos[i][0]+b*pos[i][1]+pos[i][2]<=a*pos[j][0]+b*pos[j][1]+pos[j][2])
   # Reflection is valid for one distinguished singleton shape only.
   types=Counter(tuple(sorted(items[i])) if rotate else tuple(items[i]) for i in ids)
   single=[i for i in ids if types[tuple(sorted(items[i])) if rotate else tuple(items[i])]==1]
   if single and fixed is None:
    chosen=max(single,key=lambda i:math.prod(items[i]))
    for a in range(3):m.addCons(2*pos[chosen][a]+dim[chosen][a]<=C[a])
   if fixed is not None:
    for p in fixed:
     i=p['id']
     for a in range(3):m.addCons(pos[i][a]==p['position'][a]);m.addCons(dim[i][a]==p['dims'][a])
  def extract():
   result=[]
   for i in ids:
    d=choices[i][max(range(len(rot[i])),key=lambda j:m.getVal(rot[i][j]))]
    result.append(dict(id=i,position=[int(round(m.getVal(v))) for v in pos[i]],dims=list(d)))
   return result
  metadata=dict(geometric_pairs=len(ids)*(len(ids)-1)//2)
 elif formulation=='placements':
  shapes=Counter(tuple(sorted(items[i])) if rotate else tuple(items[i]) for i in ids);boxes=list(shapes.elements());records=[];cells=[[] for _ in range(math.prod(C))]
  for shape,n in shapes.items():
   others=boxes.copy();others.remove(shape);coords=[]
   for a,cap in enumerate(C):
    sums={0}
    for other in others:
     edges=set(other) if rotate else {other[a]}
     sums|={s+d for s in tuple(sums) for d in edges if s+d<cap}
    coords.append(sorted(sums))
   vs=[]
   for d in orientations(shape,C,rotate):
    for p in product(*[[s for s in coords[a] if s+d[a]<=C[a]] for a in range(3)]):
     idx=len(records);v=m.addVar(vtype='B',name=f'place{idx}');vs.append(v);records.append((v,shape,p,d))
     for x in range(p[0],p[0]+d[0]):
      for y in range(p[1],p[1]+d[1]):
       for z in range(p[2],p[2]+d[2]):cells[(x*C[1]+y)*C[2]+z].append(idx)
   m.addCons(quicksum(vs)==n)
  seen=set()
  for row in cells:
   key=tuple(row)
   if len(key)>1 and key not in seen:m.addCons(quicksum(records[i][0] for i in row)<=1);seen.add(key)
  if fixed is not None:
   wanted={(tuple(sorted(items[p['id']])) if rotate else tuple(items[p['id']]),tuple(p['position']),tuple(p['dims'])) for p in fixed}
   found={(s,p,d) for v,s,p,d in records if (s,p,d) in wanted}
   if found!=wanted:raise ValueError('Fixed layout not represented in this normal-coordinate placement domain')
   for v,s,p,d in records:m.addCons(v==int((s,p,d) in wanted))
  def extract():
   available={s:[i for i in ids if (tuple(sorted(items[i])) if rotate else tuple(items[i]))==s] for s in shapes};result=[]
   for v,s,p,d in records:
    if m.getVal(v)>.5:result.append(dict(id=available[s].pop(),position=list(p),dims=list(d)))
   return result
  metadata=dict(candidate_placements=len(records),distinct_occupancy_constraints=len(seen))
 else:raise ValueError(formulation)
 return m,extract,metadata

def solve(items,C,formulation='position',seconds=300,rotate=True,fixed=None,log=None):
 start=time.perf_counter();m,extract,meta=build(items,C,formulation,rotate,fixed);setup=time.perf_counter()-start
 if log:m.setLogfile(str(log))
 else:m.hideOutput()
 m.setRealParam('limits/time',float(seconds));m.optimize();status=str(m.getStatus());placements=extract() if m.getNSols()>0 else None
 if placements:validate(items,C,placements,rotate)
 verdict='FEASIBLE' if placements is not None else 'INFEASIBLE' if status=='infeasible' else 'UNKNOWN'
 result=dict(verdict=verdict,scip_status=status,formulation=formulation,solver_limit_seconds=seconds,setup_seconds=setup,solve_seconds=m.getSolvingTime(),wall_seconds=time.perf_counter()-start,nodes=m.getNNodes(),variables=m.getNVars(),constraints=m.getNConss(),placements=placements,metadata=meta,threads=1,seed=0)
 m.freeProb();return result

def main():
 import argparse
 from pathlib import Path
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('instance');parser.add_argument('--formulation',choices=['position','placements'],default='position');parser.add_argument('--seconds',type=float,default=300);parser.add_argument('--output',required=True);parser.add_argument('--no-rotations',action='store_true')
 args=parser.parse_args()
 if args.seconds<=0:parser.error('Time limit must be positive')
 target=Path(args.output);log=target.with_suffix('.scip.log')
 if target.exists() or log.exists():raise FileExistsError('Choose a new output/log path')
 target.parent.mkdir(parents=True,exist_ok=True)
 raw=json.loads(Path(args.instance).read_text());C=tuple(raw['container']);items={int(i):tuple(v) for i,v in raw['items'].items()};rotate=bool(raw.get('allow_rotations',True)) and not args.no_rotations
 if raw.get('m',1)!=1:raise ValueError('This adapter solves one-container, all-boxes feasibility only')
 if any(len(d)!=3 or any(v<=0 or int(v)!=v for v in d) for d in [C]+list(items.values())):raise ValueError('Positive integer container and box dimensions required')
 cap=raw.get('weight_capacity',raw.get('capacity_per_tour'));weight=sum(raw.get('weights',{}).values())
 if cap is not None and weight>cap:result=dict(verdict='INFEASIBLE',reason='total weight exceeds capacity')
 else:result=solve(items,C,args.formulation,args.seconds,rotate=rotate,log=log)
 result.update(instance=str(Path(args.instance).resolve()),all_boxes_required=True,box_count=len(items),allow_rotations=rotate)
 with target.open('x') as file:file.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result))
if __name__=='__main__':main()
