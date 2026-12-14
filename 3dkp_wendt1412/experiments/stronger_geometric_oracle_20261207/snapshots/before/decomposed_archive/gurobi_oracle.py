"""Complete normal-coordinate placement oracle, with optional Gurobi fallback.

No restricted placement domain can prove infeasibility. The model-size guard
either returns UNKNOWN or chooses the complete integer-coordinate formulation.
Native Gurobi infeasibility is a numerical solver conclusion, not a proof log.
"""
from collections import defaultdict
from itertools import combinations, product
import math
import time
import numpy as np
from .exact import orientations, validate_packing


def _gurobi():
    try:
        import gurobipy
        return gurobipy
    except ImportError as exc:
        raise RuntimeError('Install orthogonal-packing-bounds[gurobi] to use a Gurobi oracle') from exc


def _seed_points(C,lo,hi):
    # Occupancy changes only at placement endpoints. Materialize the full
    # compressed family for small models; retain lazy enforcement for larger ones.
    axes=[sorted({int(v) for v in np.concatenate((lo[:,k],hi[:,k])) if v<C[k]}) for k in range(3)]
    cells=math.prod(map(len,axes))
    if cells>5000 or cells*len(lo)>30000000:
        axes=[sorted({0,(c-1)//4,(c-1)//2,3*(c-1)//4,c-1}) for c in C]
    return product(*axes)


class GurobiOracle:
    """One selected item set; model construction persists across budget slices."""
    def __init__(self, payload, selected, seed=0, backend='gurobi-auto', placement_limit=100000):
        if backend not in ('gurobi-auto','gurobi-placement','gurobi-position'):
            raise ValueError('Unknown Gurobi oracle backend')
        if type(placement_limit) is not int or placement_limit<1:
            raise ValueError('placement_limit must be a positive integer')
        self.lib=_gurobi();self.payload=payload;self.ids=sorted(set(selected))
        if any(type(i) is not int or not 0<=i<len(payload['items']) for i in self.ids):
            raise ValueError('Invalid selected item')
        self.seed=seed;self.backend=backend;self.limit=placement_limit
        self.env=None;self.callback=None;self.errors=[];self.model=None;self.handler=None;self.extract=None;self.ready=False;self.terminal=None
        self.meta=dict(backend=backend,formulation=None,placement_limit=placement_limit,
                       placement_count=0,placement_count_complete=False,occupancy_cuts=0,lazy_occupancy_cuts=0,
                       build_seconds=0.,solve_seconds=0.,nodes=0,fallback_reason=None)
        self.builder=self._build()

    def _new_model(self,name):
        gp=self.lib
        self.env=gp.Env(empty=True);self.env.setParam('OutputFlag',0);self.env.start()
        m=gp.Model(name,env=self.env);self.model=m
        m.Params.Threads=1;m.Params.Seed=self.seed
        m.Params.FeasibilityTol=1e-8;m.Params.IntFeasTol=1e-8;m.Params.SolutionLimit=1
        return m

    def _build(self):
        P=self.payload;C=P['container'];ids=self.ids;rotate=P['allow_rotations']
        if not ids:
            self.terminal=dict(status='FEASIBLE',packing=[],core=[]);return
        if sum(math.prod(P['items'][i][0]) for i in ids)>math.prod(C):
            self.terminal=dict(status='INFEASIBLE',packing=None,core=ids,proof='volume');return
        groups=defaultdict(list)
        for i in ids:
            a=P['items'][i][0]
            if not orientations(a,C,rotate):
                self.terminal=dict(status='INFEASIBLE',packing=None,core=[i],proof='individual fit');return
            groups[tuple(sorted(a)) if rotate else tuple(a)].append(i)
        if self.backend=='gurobi-position':
            yield from self._position(groups);return
        boxes=[shape for shape,members in groups.items() for _ in members]
        domains=[];count=0
        for shape in groups:
            others=boxes.copy();others.remove(shape);coords=[]
            for axis,cap in enumerate(C):
                sums={0}
                for other in others:
                    edges=set(other) if rotate else {other[axis]}
                    # Each other physical box contributes at most one edge.
                    sums|={s+d for s in tuple(sums) for d in edges if s+d<cap}
                    yield
                coords.append(sorted(sums))
            for dims in orientations(shape,C,rotate):
                axis_coords=[[s for s in coords[k] if s+dims[k]<=C[k]] for k in range(3)]
                count+=math.prod(map(len,axis_coords))
                domains.append((shape,dims,axis_coords))
            self.meta['placement_count']=count
            if count>self.limit:
                self.meta['fallback_reason']='complete placement domain exceeds variable limit'
                if self.backend=='gurobi-placement':
                    self.terminal=dict(status='UNKNOWN',packing=None,core=[],reason='placement_limit',exhausted=True)
                    return
                yield from self._position(groups);return
        self.meta['placement_count_complete']=True
        yield from self._placements(groups,domains)

    def _placements(self,groups,domains):
        self.meta['formulation']='placements';m=self._new_model('normal_coordinate_placements')
        gp=self.lib;records=[];vs=[];by_shape=defaultdict(list)
        for shape,dims,axes in domains:
            for pos in product(*axes):
                v=m.addVar(vtype=gp.GRB.BINARY,name=f'place{len(vs)}')
                vs.append(v);records.append((shape,pos,dims));by_shape[shape].append(v)
                if len(vs)%256==0:yield
        for shape,members in groups.items():
            m.addConstr(gp.quicksum(by_shape[shape])==len(members));yield
        lo=np.array([r[1] for r in records],dtype=np.int64)
        hi=lo+np.array([r[2] for r in records],dtype=np.int64)
        def covering(point):return np.flatnonzero(np.all((lo<=point)&(np.asarray(point)<hi),axis=1))
        m.Params.LazyConstraints=1
        def callback(model,where):
            if where!=gp.GRB.Callback.MIPSOL:return
            try:
                chosen=np.flatnonzero(np.asarray(model.cbGetSolution(vs))>.5);points=set()
                for i,j in combinations(chosen,2):
                    point=np.maximum(lo[i],lo[j])
                    if np.all(point<np.minimum(hi[i],hi[j])):
                        points.add(tuple(map(int,point)))
                        if len(points)>=32:break
                for point in sorted(points):
                    model.cbLazy(gp.quicksum(vs[int(j)] for j in covering(point))<=1)
                    self.meta['occupancy_cuts']+=1;self.meta['lazy_occupancy_cuts']+=1
            except Exception as exc:
                self.errors.append(exc);model.terminate()
        self.callback=callback
        for point in _seed_points(self.payload['container'],lo,hi):
            js=covering(point)
            if len(js)>1:
                m.addConstr(gp.quicksum(vs[int(j)] for j in js)<=1);self.meta['occupancy_cuts']+=1
            yield
        def extract():
            available={s:list(members) for s,members in groups.items()};packing=[]
            for value,(shape,pos,dims) in zip(m.getAttr('X',vs),records):
                if value>.5:packing.append(dict(item=available[shape].pop(),position=list(pos),dimensions=list(dims)))
            return packing
        self.extract=extract

    def _position(self,groups):
        self.meta['formulation']='position';m=self._new_model('integer_coordinate_fallback')
        gp=self.lib;qsum=gp.quicksum;C=self.payload['container'];pos={};dim={};rot={};choices={}
        for i in self.ids:
            choices[i]=orientations(self.payload['items'][i][0],C,self.payload['allow_rotations'])
            rot[i]=[m.addVar(vtype=gp.GRB.BINARY,name=f'r{i}_{j}') for j in range(len(choices[i]))]
            m.addConstr(qsum(rot[i])==1)
            dim[i]=[qsum(d[a]*v for d,v in zip(choices[i],rot[i])) for a in range(3)]
            pos[i]=[m.addVar(vtype=gp.GRB.INTEGER,lb=0,ub=C[a]-min(d[a] for d in choices[i]),name=f'p{i}_{a}') for a in range(3)]
            for a in range(3):m.addConstr(pos[i][a]+dim[i][a]<=C[a])
            yield
        for i,j in combinations(self.ids,2):
            sep=[]
            for a in range(3):
                for left,right in ((i,j),(j,i)):
                    b=m.addVar(vtype=gp.GRB.BINARY);sep.append(b)
                    expr=pos[left][a]+dim[left][a]-pos[right][a]
                    m.addConstr(expr<=C[a]*(1-b));m.addGenConstrIndicator(b,True,expr<=0)
            m.addConstr(qsum(sep)>=1);yield
        for members in groups.values():
            for i,j in zip(members,members[1:]):m.addConstr(pos[i][0]<=pos[j][0])
        single=[members[0] for members in groups.values() if len(members)==1]
        if single:
            anchor=max(single,key=lambda i:math.prod(self.payload['items'][i][0]))
            for a in range(3):m.addConstr(2*pos[anchor][a]+dim[anchor][a]<=C[a])
        def extract():
            return [dict(item=i,position=[int(round(v.X)) for v in pos[i]],
                         dimensions=list(choices[i][max(range(len(rot[i])),key=lambda j:rot[i][j].X)])) for i in self.ids]
        self.extract=extract

    def run(self,seconds):
        if not math.isfinite(seconds) or seconds<0:raise ValueError('Invalid oracle time budget')
        end=time.perf_counter()+seconds;t=time.perf_counter()
        while not self.ready and time.perf_counter()<end:
            try:next(self.builder)
            except StopIteration:self.ready=True
        self.meta['build_seconds']+=time.perf_counter()-t
        if self.terminal is not None:return dict(self.terminal,metadata=dict(self.meta))
        if not self.ready or time.perf_counter()>=end:
            return dict(status='UNKNOWN',packing=None,core=[],reason='construction_or_budget',metadata=dict(self.meta))
        m=self.model;m.Params.TimeLimit=max(.001,end-time.perf_counter());t=time.perf_counter()
        m.optimize(self.callback)
        self.meta['solve_seconds']+=time.perf_counter()-t
        self.meta.update(gurobi_status=int(m.Status),nodes=int(m.NodeCount))
        if self.errors:raise self.errors[0]
        if m.SolCount:
            packing=self.extract();validate_packing(self.payload,packing,self.ids)
            self.terminal=dict(status='FEASIBLE',packing=packing,core=[])
        elif m.Status==self.lib.GRB.INFEASIBLE:
            self.terminal=dict(status='INFEASIBLE',packing=None,core=list(self.ids),
                               proof='Gurobi complete '+self.meta['formulation']+' model')
        return dict(self.terminal or dict(status='UNKNOWN',packing=None,core=[]),metadata=dict(self.meta))

    def close(self):
        if self.builder is not None:self.builder.close();self.builder=None
        if self.model is not None:self.model.dispose();self.model=None
        if self.env is not None:self.env.dispose();self.env=None
        self.extract=None;self.callback=None


def packing_oracle_gurobi(payload,selected,time_limit=5,seed=0,backend='gurobi-auto',placement_limit=100000):
    session=GurobiOracle(payload,selected,seed,backend,placement_limit)
    try:return session.run(time_limit)
    finally:session.close()


def reduce_infeasible_core(payload,selected,time_limit=5,trial_seconds=.5,seed=0,
                           backend='gurobi-auto',placement_limit=100000):
    """Shrink an already proved infeasible selection; UNKNOWN never removes items.

    The caller must supply a nonempty, proved infeasible set. Each accepted
    deletion has its own complete-model proof. Feasible trials retain witnesses.
    """
    if not math.isfinite(time_limit) or time_limit<0:raise ValueError('Invalid reduction budget')
    if not math.isfinite(trial_seconds) or trial_seconds<=0:raise ValueError('Invalid deletion budget')
    core=sorted(set(selected))
    if not core:raise ValueError('An infeasible core must be nonempty')
    started=time.perf_counter();deadline=started+time_limit;trials=[];uncertain=set();complete=True
    for item in list(core):
        if time.perf_counter()>=deadline:complete=False;break
        subset=[i for i in core if i!=item];t=time.perf_counter()
        trial_end=min(deadline,t+trial_seconds)
        session=GurobiOracle(payload,subset,seed,backend,placement_limit)
        try:
            result=session.run(max(0,trial_end-time.perf_counter()))
        finally:session.close()
        trials.append(dict(removed_candidate=item,items=subset,seconds=time.perf_counter()-t,**result))
        if result['status']=='INFEASIBLE':core=subset
        elif result['status']!='FEASIBLE':uncertain.add(item)
    return dict(original_core=sorted(set(selected)),core=core,trials=trials,
                budget_seconds=time_limit,trial_limit_seconds=trial_seconds,
                seconds=time.perf_counter()-started,
                inclusion_minimal=complete and not uncertain.intersection(core))
