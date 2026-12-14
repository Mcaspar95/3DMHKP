"""Complete normal-coordinate placement oracle, with optional SCIP fallback.

No restricted placement domain can prove infeasibility. The model-size guard
either returns UNKNOWN or chooses the complete integer-coordinate formulation.
Native SCIP infeasibility is a numerical solver conclusion, not a proof log.
"""
from collections import defaultdict
from itertools import combinations, product
import math
import time
import numpy as np
from .exact import orientations, validate_packing


def _scip():
    try:
        import pyscipopt
        return pyscipopt
    except ImportError as exc:
        raise RuntimeError('Install orthogonal-packing-bounds[scip] to use a SCIP oracle') from exc


def _seed_points(C,lo,hi):
    # Occupancy changes only at placement endpoints. Materialize the full
    # compressed family for small models; retain lazy enforcement for larger ones.
    axes=[sorted({int(v) for v in np.concatenate((lo[:,k],hi[:,k])) if v<C[k]}) for k in range(3)]
    cells=math.prod(map(len,axes))
    if cells>5000 or cells*len(lo)>30000000:
        axes=[sorted({0,(c-1)//4,(c-1)//2,3*(c-1)//4,c-1}) for c in C]
    return product(*axes)


class SCIPOracle:
    """One selected item set; construction/search persist across budget slices."""
    def __init__(self, payload, selected, seed=0, backend='scip-auto', placement_limit=100000):
        if backend not in ('scip-auto','scip-placement','scip-position'):
            raise ValueError('Unknown SCIP oracle backend')
        if type(placement_limit) is not int or placement_limit<1:
            raise ValueError('placement_limit must be a positive integer')
        self.lib=_scip();self.payload=payload;self.ids=sorted(set(selected))
        if any(type(i) is not int or not 0<=i<len(payload['items']) for i in self.ids):
            raise ValueError('Invalid selected item')
        self.seed=seed;self.backend=backend;self.limit=placement_limit
        self.model=None;self.handler=None;self.extract=None;self.ready=False;self.terminal=None
        self.meta=dict(backend=backend,formulation=None,placement_limit=placement_limit,
                       placement_count=0,placement_count_complete=False,occupancy_cuts=0,lazy_occupancy_cuts=0,
                       build_seconds=0.,solve_seconds=0.,nodes=0,fallback_reason=None)
        self.builder=self._build()

    def _new_model(self, name):
        m=self.lib.Model(name);m.hideOutput()
        m.setIntParam('parallel/maxnthreads',1);m.setIntParam('lp/threads',1)
        m.setIntParam('randomization/randomseedshift',self.seed)
        m.setRealParam('numerics/feastol',1e-8)
        # A valid witness suffices for this zero-objective feasibility problem.
        m.setIntParam('limits/solutions',1)
        self.model=m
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
        if self.backend=='scip-position':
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
                if self.backend=='scip-placement':
                    self.terminal=dict(status='UNKNOWN',packing=None,core=[],reason='placement_limit',exhausted=True)
                    return
                yield from self._position(groups);return
        self.meta['placement_count_complete']=True
        yield from self._placements(groups,domains)

    def _placements(self,groups,domains):
        self.meta['formulation']='placements';m=self._new_model('normal_coordinate_placements')
        qsum=self.lib.quicksum;records=[];vs=[];by_shape=defaultdict(list)
        for shape,dims,axes in domains:
            for pos in product(*axes):
                v=m.addVar(vtype='B',name=f'place{len(vs)}')
                vs.append(v);records.append((shape,pos,dims));by_shape[shape].append(v)
                if len(vs)%256==0:yield
        for shape,members in groups.items():
            m.addCons(qsum(by_shape[shape])==len(members));yield
        lo=np.array([r[1] for r in records],dtype=np.int64)
        hi=lo+np.array([r[2] for r in records],dtype=np.int64)
        lib=self.lib;meta=self.meta

        class Occupancy(lib.Conshdlr):
            """Enforce the complete cell-occupancy family without materializing it."""
            def conflicts(self,solution=None,first=False):
                chosen=[i for i,v in enumerate(vs) if self.model.getSolVal(solution,v)>.5]
                points=[]
                for i,j in combinations(chosen,2):
                    point=np.maximum(lo[i],lo[j])
                    if np.all(point<np.minimum(hi[i],hi[j])):
                        points.append(tuple(map(int,point)))
                        if first:return points
                return sorted(set(points))

            def conscheck(self,constraints,solution,checkintegrality,checklprows,printreason,completely):
                return {'result':lib.SCIP_RESULT.INFEASIBLE if self.conflicts(solution,True) else lib.SCIP_RESULT.FEASIBLE}

            def consenfolp(self,constraints,nusefulconss,solinfeasible):
                points=self.conflicts()
                for point in points[:32]:
                    covering=np.flatnonzero(np.all((lo<=point)&(np.array(point)<hi),axis=1))
                    self.model.addCons(qsum(vs[int(j)] for j in covering)<=1)
                    meta['occupancy_cuts']+=1
                    meta['lazy_occupancy_cuts']+=1
                return {'result':lib.SCIP_RESULT.CONSADDED if points else lib.SCIP_RESULT.FEASIBLE}

            def consenfops(self,constraints,nusefulconss,solinfeasible,objinfeasible):
                return {'result':lib.SCIP_RESULT.SOLVELP}

            def conslock(self,constraint,locktype,nlockspos,nlocksneg):
                for v in vs:self.model.addVarLocksType(v,locktype,nlocksneg,nlockspos)

        handler=Occupancy();self.handler=handler
        m.includeConshdlr(handler,'occupancy','complete placement nonoverlap',
                         chckpriority=-10,enfopriority=-10)
        m.addPyCons(m.createCons(handler,'all_placements_nonoverlap'))
        # A small initial family strengthens the root LP. All other occupied-cell
        # inequalities remain enforced by the handler, including heuristic solutions.
        for point in _seed_points(self.payload['container'],lo,hi):
            covering=np.flatnonzero(np.all((lo<=point)&(np.array(point)<hi),axis=1))
            if len(covering)>1:
                m.addCons(qsum(vs[int(j)] for j in covering)<=1);meta['occupancy_cuts']+=1
            yield

        def extract():
            available={s:list(members) for s,members in groups.items()};packing=[]
            for v,(shape,pos,dims) in zip(vs,records):
                if m.getVal(v)>.5:
                    packing.append(dict(item=available[shape].pop(),position=list(pos),dimensions=list(dims)))
            return packing
        self.extract=extract

    def _position(self,groups):
        self.meta['formulation']='position';m=self._new_model('integer_coordinate_fallback')
        qsum=self.lib.quicksum;C=self.payload['container'];pos={};dim={};rot={};choices={}
        for i in self.ids:
            choices[i]=orientations(self.payload['items'][i][0],C,self.payload['allow_rotations'])
            rot[i]=[m.addVar(vtype='B',name=f'r{i}_{j}') for j in range(len(choices[i]))]
            m.addCons(qsum(rot[i])==1)
            dim[i]=[qsum(d[a]*v for d,v in zip(choices[i],rot[i])) for a in range(3)]
            pos[i]=[m.addVar(vtype='I',lb=0,ub=C[a]-min(d[a] for d in choices[i]),name=f'p{i}_{a}') for a in range(3)]
            for a in range(3):m.addCons(pos[i][a]+dim[i][a]<=C[a])
            yield
        for i,j in combinations(self.ids,2):
            sep=[]
            for a in range(3):
                for left,right in ((i,j),(j,i)):
                    b=m.addVar(vtype='B');sep.append(b)
                    expr=pos[left][a]+dim[left][a]-pos[right][a]
                    m.addCons(expr<=C[a]*(1-b));m.addConsIndicator(expr<=0,binvar=b)
            m.addCons(qsum(sep)>=1);yield
        for members in groups.values():
            for i,j in zip(members,members[1:]):m.addCons(pos[i][0]<=pos[j][0])
        # Use a singleton anchor: reflection then relabeling identical shapes does
        # not change this item's identity or invalidate the symmetry conditions.
        single=[members[0] for members in groups.values() if len(members)==1]
        if single:
            anchor=max(single,key=lambda i:math.prod(self.payload['items'][i][0]))
            for a in range(3):m.addCons(2*pos[anchor][a]+dim[anchor][a]<=C[a])
        def extract():
            return [dict(item=i,position=[int(round(m.getVal(v))) for v in pos[i]],
                         dimensions=list(choices[i][max(range(len(rot[i])),key=lambda j:m.getVal(rot[i][j]))])) for i in self.ids]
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
        m=self.model
        m.setRealParam('limits/time',m.getSolvingTime()+max(.001,end-time.perf_counter()))
        m.optimize()
        self.meta.update(scip_status=str(m.getStatus()),solve_seconds=m.getSolvingTime(),nodes=m.getNNodes())
        if m.getNSols()>0:
            packing=self.extract()
            validate_packing(self.payload,packing,self.ids)
            self.terminal=dict(status='FEASIBLE',packing=packing,core=[])
        elif str(m.getStatus())=='infeasible':
            self.terminal=dict(status='INFEASIBLE',packing=None,core=list(self.ids),
                               proof='SCIP complete '+self.meta['formulation']+' model')
        return dict(self.terminal or dict(status='UNKNOWN',packing=None,core=[]),metadata=dict(self.meta))

    def close(self):
        if self.builder is not None:self.builder.close();self.builder=None
        if self.model is not None:
            self.model.freeProb();self.model=None
        self.extract=None;self.handler=None


def packing_oracle_scip(payload,selected,time_limit=5,seed=0,backend='scip-auto',placement_limit=100000):
    session=SCIPOracle(payload,selected,seed,backend,placement_limit)
    try:return session.run(time_limit)
    finally:session.close()
