"""Complete two-axis placement master plus exact one-axis scheduling.

Bar capacity is a necessary relaxation, never a feasibility witness. Only a
validated 3D layout returns FEASIBLE. A scheduling core excludes the corresponding
column multiplicities, not the physical selected items globally.
"""
from collections import defaultdict,Counter
from itertools import product,combinations
import math,time
import numpy as np


def _schedule(payload,expanded,vertical,C,deadline,seed):
    from ortools.sat.python import cp_model as cp
    from packing_geometry import validate_packing
    u,v=[k for k in range(3) if k!=vertical];m=cp.CpModel();p=[];intervals=[];present=[]
    for i,(_,item,pos,d) in enumerate(expanded):
        x=m.new_int_var(0,C[vertical]-d[vertical],f'z{i}');a=m.new_bool_var(f'a{i}')
        p.append(x);present.append(a);intervals.append(m.new_optional_fixed_size_interval_var(x,d[vertical],a,f'int{i}'))
    m.add_assumptions(present);mapping={a.index:i for i,a in enumerate(present)}
    for i,j in combinations(range(len(expanded)),2):
        _,_,a,da=expanded[i];_,_,b,db=expanded[j]
        if all(a[k]<b[k]+db[k] and b[k]<a[k]+da[k] for k in (u,v)):
            m.add_no_overlap([intervals[i],intervals[j]])
        if a==b and da==db:m.add(p[i]<=p[j]).only_enforce_if([present[i],present[j]])
    # Full rectangle cliques strengthen the pairwise scheduling constraints.
    points=product(sorted({x[2][u] for x in expanded}),sorted({x[2][v] for x in expanded}));seen=set()
    for x,y in points:
        row=tuple(i for i,(_,_,pos,d) in enumerate(expanded) if pos[u]<=x<pos[u]+d[u] and pos[v]<=y<pos[v]+d[v])
        if len(row)>2 and row not in seen:m.add_no_overlap([intervals[i] for i in row]);seen.add(row)
    m.add_cumulative(intervals,[d[u]*d[v] for _,_,_,d in expanded],C[u]*C[v])
    remaining=deadline-time.perf_counter()
    if remaining<=0:return dict(status='UNKNOWN',branches=0)
    s=cp.CpSolver();s.parameters.num_search_workers=1;s.parameters.random_seed=seed;s.parameters.max_time_in_seconds=remaining
    status=s.solve(m);meta=dict(branches=s.num_branches)
    if status==cp.MODEL_INVALID:raise RuntimeError('Invalid vertical model: '+s.solution_info())
    if status==cp.INFEASIBLE:
        core=[mapping[int(a)] for a in s.sufficient_assumptions_for_infeasibility()]
        if not core:raise RuntimeError('Empty scheduling core')
        return dict(status='INFEASIBLE',core=core,**meta)
    if status in (cp.OPTIMAL,cp.FEASIBLE):
        pack=[]
        for i,(_,item,pos,d) in enumerate(expanded):
            pos=list(pos);pos[vertical]=int(s.value(p[i]));pack.append(dict(item=item,position=pos,dimensions=list(d)))
        validate_packing(payload,pack)
        return dict(status='FEASIBLE',packing=pack,**meta)
    return dict(status='UNKNOWN',**meta)


def occupancy_rows(lo,hi,deadline,byte_limit=128000000):
    """Bitset coverage, duplicate removal and exact neighbor-superset pruning."""
    grid=[sorted(set(map(int,lo[:,j]))) for j in range(2)];n=len(lo)
    estimated=len(grid[0])*len(grid[1])*((n+7)//8)
    if estimated>byte_limit:return None,dict(reason='bar bitset memory guard',estimated_bitset_bytes=estimated)
    masks=[]
    for axis,values in enumerate(grid):
        masks.append([int.from_bytes(np.packbits((lo[:,axis]<=x)&(x<hi[:,axis]),bitorder='little').tobytes(),'little') for x in values])
    previous=None;seen=set();dominated={0}
    for a in masks[0]:
        row=[a&b for b in masks[1]];seen.update(row)
        for left,right in zip(row,row[1:]):
            if left!=right:
                common=left&right
                if common==left:dominated.add(left)
                if common==right:dominated.add(right)
        if previous is not None:
            for left,right in zip(previous,row):
                if left!=right:
                    common=left&right
                    if common==left:dominated.add(left)
                    if common==right:dominated.add(right)
        previous=row
        if time.perf_counter()>=deadline:return None,dict(reason='bar bitset time limit')
    kept=sorted(seen-dominated,reverse=True);rows=[];entries=0
    for mask in kept:
        ix=np.flatnonzero(np.unpackbits(np.frombuffer(mask.to_bytes((n+7)//8,'little'),dtype=np.uint8),bitorder='little',count=n))
        entries+=len(ix)
        if entries>8000000:return None,dict(reason='bar retained nonzero guard',bar_rows_before=len(seen),bar_rows=len(kept),entries=entries)
        rows.append(tuple(map(int,ix)))
        if time.perf_counter()>=deadline:return None,dict(reason='bar row decoding time limit')
    return rows,dict(bar_rows_before=len(seen-{0}),bar_rows=len(rows),bar_nonzeros=entries,estimated_bitset_bytes=estimated,grid_points=len(grid[0])*len(grid[1]))


def packing_oracle(payload,selected,time_limit=5,seed=0,hints=None,column_limit=150000,scale_maps=True,lazy=True,lp_screen=True):
    from ortools.sat.python import cp_model as cp
    from packing_placement_oracle import placement_domains,maximal_occupancy_rows
    from packing_geometry import orientations
    started=time.perf_counter();deadline=started+time_limit;ids=sorted(set(map(int,selected)))
    if not ids:return dict(status='FEASIBLE',packing=[],core=[])
    if time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[])
    for i in ids:
        if not orientations(payload['items'][i][0],payload['container'],payload['allow_rotations']):return dict(status='INFEASIBLE',packing=None,core=[i],proof='individual fit')
    if sum(math.prod(payload['items'][i][0]) for i in ids)>math.prod(payload['container']):return dict(status='INFEASIBLE',packing=None,core=ids,proof='exact volume')
    info,meta=placement_domains(payload,ids,deadline,limit=math.inf)
    if info is None:return dict(status='UNKNOWN',packing=None,core=[],**meta)
    groups,domains,C=info
    sizes=[sum(math.prod(len(axes[j]) for j in range(3) if j!=k) for sh,d,axes in domains) for k in range(3)]
    vertical=min(range(3),key=lambda k:(sizes[k],k));u,v=[k for k in range(3) if k!=vertical]
    meta.update(method='two-axis placements and exact vertical scheduling',column_counts=sizes,vertical_axis=vertical,bar_rounds=0,schedule_calls=0,schedule_cuts=0,branches=0)
    if sizes[vertical]>column_limit:return dict(status='UNKNOWN',packing=None,core=[],reason='bar column guard',**meta)
    m=cp.CpModel();variables=[];records=[];by_shape=defaultdict(list);heights=[]
    for shape,d,axes in domains:
        for x,y in product(axes[u],axes[v]):
            pos=[0,0,0];pos[u]=x;pos[v]=y
            q=m.new_int_var(0,min(len(groups[shape]),C[vertical]//d[vertical]),f'q{len(variables)}')
            variables.append(q);by_shape[shape].append(q);records.append((shape,tuple(pos),d));heights.append(d[vertical])
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN',packing=None,core=[],reason='bar construction time limit',**meta)
    for shape,members in groups.items():m.add(sum(by_shape[shape])==len(members))
    lo=np.asarray([[p[u],p[v]] for _,p,d in records],dtype=np.int64);hi=lo+np.asarray([[d[u],d[v]] for _,p,d in records],dtype=np.int64)
    seed_points={}
    if lazy:
        rows=[]
        for point in product(*[sorted({0,*[C[k]*j//8 for j in range(1,8)]}) for k in (u,v)]):
            row=tuple(map(int,np.flatnonzero(np.all((lo<=point)&(point<hi),axis=1))))
            if row:rows.append(row);seed_points.setdefault(row,tuple(map(int,point)))
        rows=list(dict.fromkeys(rows));meta.update(bar_rows_before=len(rows),bar_rows=len(rows))
    else:
        rows,row_meta=occupancy_rows(lo,hi,deadline);meta.update(row_meta)
        if rows is None:return dict(status='UNKNOWN',packing=None,core=[],**meta)
    weights=[(heights,C[vertical])]
    if scale_maps:
        from native_packing_bounds import core
        lengths=sorted(set(heights));index={h:j for j,h in enumerate(lengths)}
        from fractions import Fraction
        candidates=[]
        kinds={(shape,d) for shape,pos,d in records}
        for w,b,*_ in core.axis(C[vertical],lengths,'rounding',True):
            value=sum(len(groups[shape])*min(d[u]*d[v]*int(w[index[d[vertical]]]) for sh,d in kinds if sh==shape) for shape in groups)
            candidates.append((Fraction(value,int(b)*C[u]*C[v]),list(map(int,w)),int(b)))
        for score,w,b in sorted(candidates,reverse=True)[:(8 if len(records)<=5000 else 2)]:weights.append(([w[index[h]] for h in heights],b))
    meta['vertical_scales']=len(weights)
    seen=set();ordered_rows=[];row_points=[];meta['bar_rows']=0;meta['bar_refinement_rounds']=0
    def add_row(row,point=None):
        if not row or row in seen:return
        seen.add(row);ordered_rows.append(row);row_points.append(seed_points.get(row,point));meta['bar_rows']+=1
        for w,b in weights:
            js=[j for j in row if w[j]]
            if js:m.add(cp.LinearExpr.weighted_sum([variables[j] for j in js],[w[j] for j in js])<=b)
    for row in rows:
        add_row(row)
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN',packing=None,core=[],reason='bar inequality time limit',**meta)
    if payload['allow_rotations'] and C[u]==C[v] and meta['thresholds'][u]==meta['thresholds'][v]:
        m.add(cp.LinearExpr.weighted_sum(variables,[pos[u]-pos[v] for sh,pos,d in records])<=0)
        meta['axis_exchange_symmetry']=True
    meta['bar_lp_rounds']=0;meta['bar_lp_seconds']=0.
    if lp_screen and lazy:
        from native_packing_bounds import certified_lp
        from scipy.sparse import csr_matrix
        from fractions import Fraction
        lp_deadline=min(deadline,time.perf_counter()+min(6.,.2*max(0,deadline-time.perf_counter())))
        upper_counts=np.array([min(len(groups[sh]),C[vertical]//d[vertical]) for sh,pos,d in records],dtype=np.int64)
        group_indices={sh:[j for j,(g,pos,d) in enumerate(records) if g==sh] for sh in groups}
        for trial in range(4):
            if time.perf_counter()>=lp_deadline:break
            t=time.perf_counter();values=[];indices=[];ptr=[0];caps=[]
            for sh,js in group_indices.items():
                values.extend(int(upper_counts[j]) for j in js);indices.extend(js);ptr.append(len(values));caps.append(len(groups[sh]))
            for row in ordered_rows:
                for w,b in weights:
                    js=[j for j in row if w[j]]
                    values.extend(int(w[j])*int(upper_counts[j]) for j in js);indices.extend(js);ptr.append(len(values));caps.append(b)
            A=csr_matrix((np.array(values,dtype=np.int64),indices,ptr),shape=(len(caps),len(records)))
            if time.perf_counter()>=lp_deadline:break
            upper,y,certificate=certified_lp(upper_counts.astype(float),A,np.array(caps,dtype=np.int64),seconds=min(1.,lp_deadline-time.perf_counter()))
            meta['bar_lp_rounds']+=1;meta['bar_lp_seconds']+=time.perf_counter()-t
            meta['bar_lp_upper']=[upper.numerator,upper.denominator]
            if upper<len(ids):
                heights_unique=sorted(set(heights));positions={h:heights.index(h) for h in heights_unique}
                meta['bar_lp_proof']=dict(points=row_points,heights=heights_unique,scales=[dict(weights=[w[positions[h]] for h in heights_unique],capacity=b) for w,b in weights],certificate=certificate)
                return dict(status='INFEASIBLE',packing=None,core=ids,proof='exact rational bar LP upper below selected count',**meta)
            # Floating primal values only choose which valid integer rows to add.
            q=np.maximum(0,np.minimum(upper_counts,np.asarray(y)*upper_counts));xs=sorted(set(map(int,lo[:,0])));ys=sorted(set(map(int,lo[:,1])))
            x0=np.searchsorted(xs,lo[:,0]);x1=np.searchsorted(xs,hi[:,0]);y0=np.searchsorted(ys,lo[:,1]);y1=np.searchsorted(ys,hi[:,1]);violations={}
            for w,b in weights:
                delta=np.zeros((len(xs)+1,len(ys)+1));amount=q*np.asarray(w)
                np.add.at(delta,(x0,y0),amount);np.add.at(delta,(x1,y0),-amount);np.add.at(delta,(x0,y1),-amount);np.add.at(delta,(x1,y1),amount)
                activity=delta.cumsum(0).cumsum(1)[:-1,:-1]/b
                flat=activity.ravel();top=np.argsort(flat)[-32:]
                for index in top:
                    if flat[index]<=1+1e-8:continue
                    a,bindex=np.unravel_index(index,activity.shape);point=(xs[a],ys[bindex]);violations[point]=max(float(flat[index]),violations.get(point,0))
            before=meta['bar_rows']
            for point,score in sorted(violations.items(),key=lambda z:(-z[1],z[0]))[:32]:
                row=tuple(map(int,np.flatnonzero(np.all((lo<=point)&(point<hi),axis=1))));add_row(row,point)
            if meta['bar_rows']==before:break
    meta['setup_seconds']=time.perf_counter()-started
    while time.perf_counter()<deadline:
        s=cp.CpSolver();s.parameters.num_search_workers=1;s.parameters.random_seed=seed;s.parameters.linearization_level=2
        s.parameters.max_time_in_seconds=max(.001,deadline-time.perf_counter());status=s.solve(m)
        meta['bar_rounds']+=1;meta['branches']+=s.num_branches
        if status==cp.MODEL_INVALID:raise RuntimeError('Invalid bar model: '+s.solution_info())
        if status==cp.INFEASIBLE:return dict(status='INFEASIBLE',packing=None,core=ids,proof='CP-SAT complete bar master with exact scheduling cuts',**meta)
        if status not in (cp.OPTIMAL,cp.FEASIBLE):break
        if lazy:
            active=[(j,int(s.value(q))) for j,q in enumerate(variables) if s.value(q)]
            active_ix=np.array([j for j,n in active],dtype=np.int64)
            active_weights=np.array([[w[j]*n for j,n in active] for w,b in weights],dtype=np.int64)
            caps=np.array([b for w,b in weights],dtype=np.int64)
            violated=[]
            for point in product(*[sorted(set(map(int,lo[active_ix,k]))) for k in range(2)]):
                cover=np.all((lo[active_ix]<=point)&(point<hi[active_ix]),axis=1)
                excess=active_weights@cover-caps
                if any(excess>0):
                    from fractions import Fraction
                    score=max(Fraction(int(a),int(b)) for a,b in zip(excess,caps))
                    violated.append((score,point))
            if violated:
                before=meta['bar_rows']
                for score,point in sorted(violated,reverse=True)[:32]:
                    row=tuple(map(int,np.flatnonzero(np.all((lo<=point)&(point<hi),axis=1))))
                    add_row(row,point)
                if before==meta['bar_rows']:raise RuntimeError('Bar model violates an active exact row')
                meta['bar_refinement_rounds']+=1
                continue
        used=defaultdict(int);expanded=[]
        for j,q in enumerate(variables):
            shape,pos,d=records[j]
            for _ in range(int(s.value(q))):
                item=groups[shape][used[shape]];used[shape]+=1;expanded.append((j,item,pos,d))
        out=_schedule(payload,expanded,vertical,C,deadline,seed);meta['schedule_calls']+=1;meta['branches']+=out['branches']
        if out['status']=='FEASIBLE':
            if {p['item'] for p in out['packing']}!=set(ids):raise RuntimeError('Incomplete bar witness')
            return dict(status='FEASIBLE',packing=out['packing'],core=[],**meta)
        if out['status']=='UNKNOWN':break
        counts=Counter(expanded[i][0] for i in out['core']);lits=[]
        for j,count in counts.items():
            b=m.new_bool_var(f'cut{meta["schedule_cuts"]}_{j}')
            m.add(variables[j]>=count).only_enforce_if(b);m.add(variables[j]<count).only_enforce_if(b.Not());lits.append(b.Not())
        m.add_bool_or(lits);meta['schedule_cuts']+=1
    return dict(status='UNKNOWN',packing=None,core=[],**meta)
