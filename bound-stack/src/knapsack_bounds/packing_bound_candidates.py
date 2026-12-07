"""Finite, rotation-safe conservative-scale candidates and certified LP cuts.

FS04 Proposition 3; group-safe adaptations of BKRS13 greedy lifting, cover
scales and sequential LP optimization. These are our finite implementations,
not the authors' software or an exhaustive literature stack. Every numerical
axis optimization is repaired/certified by an exact multiple-choice DP.
No experiment-directory imports. Integer arrays are range-checked before use.
"""
import itertools
import math
import time
from bisect import bisect_right
from fractions import Fraction

import numpy as np
from scipy.sparse import csr_matrix, diags, vstack

VERSION = 'ep3-candidates-v2.1'
FAMILIES = ('fs20', 'fs40', 'lifting', 'covers', 'slp', 'phi_composed', 'ccm1')
DEFAULT_FAMILIES = ('fs20', 'fs40', 'lifting', 'covers', 'phi_composed')


def checked(values):
    values = list(map(int, values))
    if any(v < 0 or v >= 2**53 for v in values):
        raise ValueError('Candidate coefficients outside exact supported range')
    return np.array(values, dtype=np.int64)


def normalize(w, b, label):
    b = int(b)
    if b <= 0:
        return None
    w = list(map(int, w))
    g = math.gcd(b, *w)
    w, b = checked(v//g for v in w), b//g
    if b >= 2**53 or sum(map(int,w)) >= 2**60:
        raise ValueError('Candidate row activity outside supported range')
    return w, b, label


def frontier(raw):
    out=[]
    for w,b,label in raw:
        nextmap=normalize(w,b,label)
        if nextmap is None:continue
        w,b,label=nextmap
        if not np.any(w):continue
        if any(np.all(u.astype(object)*b >= w.astype(object)*d) for u,d,_ in out):continue
        out=[(u,d,t) for u,d,t in out if not np.all(w.astype(object)*d >= u.astype(object)*b)]
        out.append((w,b,label))
    return out


def fs_map(C, lengths, k):
    if k == 0:return normalize(lengths,C,'identity')
    w=[k*int(s) if (k+1)*int(s)%C==0 else ((k+1)*int(s)//C)*C for s in lengths]
    return normalize(w,k*C,f'FS04:{k}')


def ccm1_scales(C, lengths, groups):
    """PackingSolver's f_ccm_1, retaining shared orientation coefficients.

    Reference: fontanf/packingsolver, revision 9ae71316e8856c0a312f06b61b536e44f37d0d5d,
    src/box/dual_feasible_functions.cpp (independent Python implementation).
    Each group is one physical item, with its fitting orientation alternatives.
    For threshold k, the medium pool contains the shortest qualifying length
    k <= s <= C/2 of each group, once. M(t) is its maximum cardinality at t.
    Small lengths get 0, medium lengths 1, and big lengths M(C)-M(C-s).

    Validity: at most one big item fits in an axis pattern. With it, the
    number of medium items is at most M(C-s); without it, at most M(C).
    Taking each group's shortest medium alternative only relaxes this count.
    Small items consume capacity but contribute zero. Thus every pattern
    has transformed load <= M(C), including patterns choosing rotations.
    Unlike the upstream scalar bound we do not minimize across rotations:
    the caller keeps these coefficients on the shared orientation variables.
    """
    s = [int(v) for v in lengths]
    if C <= 0 or any(v <= 0 or v > C for v in s):
        raise ValueError('CCM1 requires positive, fitting axis lengths')
    # Same folded breakpoints as upstream; zero is excluded for unit axes.
    thresholds = sorted(({min(v, C-v) for v in s} | {C//2}) - {0})
    result = []
    for k in thresholds:
        pool = []
        for group in groups:
            medium = [s[j] for j in group if k <= s[j] and 2*s[j] <= C]
            if medium:
                pool.append(min(medium))
        prefix = list(itertools.accumulate(sorted(pool)))
        capacity = bisect_right(prefix, C)
        if not capacity:
            continue
        weights = [capacity-bisect_right(prefix, C-v) if 2*v > C
                   else int(v >= k) for v in s]
        result.append(normalize(weights, capacity, f'CCM1:{k}'))
    return result


def group_dp(C, lengths, weights, groups, exclude=None, witness=False):
    """Exact axis patterns: at most one orientation per physical item."""
    weights=checked(weights)
    if sum(int(max(weights[js],default=0)) for js in groups)>=2**60:
        raise ValueError('Axis DP activity too large')
    dp=np.zeros(C+1,dtype=np.int64); parents=[]
    for i,js in enumerate(groups):
        if i==exclude:continue
        nxt=dp.copy();pick=np.full(C+1,-1,dtype=np.int64)
        options={}
        for j in js:
            s=int(lengths[j])
            if s not in options or weights[j]>weights[options[s]]:options[s]=int(j)
        for s,j in options.items():
            if not 0<s<=C:raise ValueError('Unfiltered axis length')
            trial=dp[:C+1-s]+weights[j]
            better=trial>nxt[s:]
            nxt[s:]=np.maximum(nxt[s:],trial)
            if witness:pick[s:][better]=j
        dp=nxt
        if witness:parents.append(pick)
    if not witness:return dp
    c=C;pattern=[]
    for pick in reversed(parents):
        j=int(pick[c])
        if j>=0:pattern.append(j);c-=int(lengths[j])
    assert sum(int(weights[j]) for j in pattern)==int(dp[C])
    return int(dp[C]),pattern


def lift(C, lengths, seed, groups, order, label):
    w,b,_=seed;w=w.copy()
    cap=int(group_dp(C,lengths,w,groups)[C])
    if cap==0:return None
    if cap>b:raise ValueError('Invalid seed conservative scale')
    for i in order:
        rest=group_dp(C,lengths,w,groups,exclude=i)
        js=groups[i];improved=cap-rest[C-lengths[js]]
        if np.any(improved<w[js]):raise ValueError('Invalid group lifting')
        w[js]=improved
    if int(group_dp(C,lengths,w,groups)[C])>cap:raise ValueError('Invalid lifted scale')
    return normalize(w,cap,label)


def cover_scales(C,lengths,groups,profits):
    """Literal covers: one chosen orientation per item, sum of lengths > C.

    Sum of the cover literals <= |cover|-1 is valid even if other orientations
    exist. Exact group lifting then strengthens all alternatives safely.
    """
    answer=[];seen=set()
    for choose in ('short','long'):
        js=[int(min(g,key=lambda j:int(lengths[j]))) if choose=='short'
            else int(max(g,key=lambda j:int(lengths[j]))) for g in groups]
        for order in [sorted(range(len(groups)),key=lambda i:-int(lengths[js[i]])),
                      sorted(range(len(groups)),key=lambda i:-profits[i])]:
            cover=[];total=0
            for i in order:
                cover.append(js[i]);total+=int(lengths[js[i]])
                if total>C:break
            if total<=C:continue
            for j in list(reversed(cover)):
                if total-int(lengths[j])>C:cover.remove(j);total-=int(lengths[j])
            key=tuple(sorted(cover))
            if key in seen:continue
            seen.add(key);w=np.zeros(len(lengths),dtype=np.int64);w[cover]=1
            seed=(w,len(cover)-1,'cover')
            lifted=lift(C,lengths,seed,groups,order,f'lifted_cover:{choose}:{key}')
            if lifted:answer.append(lifted)
    return answer


def _highs(p,A,b,seconds=5):
    import highspy
    A=csr_matrix(A);h=highspy.Highs()
    for key,value in [('output_flag',False),('threads',1),('time_limit',max(.001,float(seconds)))]:
        if h.setOptionValue(key,value)==highspy.HighsStatus.kError:raise RuntimeError(key)
    n=len(p)
    h.addCols(n,-np.asarray(p,dtype=float),np.zeros(n),np.ones(n),0,
              np.zeros(n+1,dtype=np.int32),np.array([],dtype=np.int32),np.array([],dtype=float))
    h.addRows(A.shape[0],np.full(A.shape[0],-np.inf),np.asarray(b,dtype=float),A.nnz,
              A.indptr.astype(np.int32),A.indices.astype(np.int32),A.data)
    h.run()
    return h.getSolution(),h.modelStatusToString(h.getModelStatus())


def certified_lp(p,A,b,seconds=5):
    """Any nonnegative multipliers yield an exact, independently checkable UB."""
    from .packing_bounds_backend import native_enabled
    if native_enabled():
        from .native_packing_bounds import certified_lp as native_lp
        return native_lp(p, A, b, seconds)
    A=csr_matrix(A);b=np.asarray(b);scaled=diags(1/b)@A
    sol,status=_highs(p,scaled,np.ones(len(b)),seconds)
    residual=[Fraction(float(v)) for v in p];bound=Fraction(0);multipliers=[]
    if sol.dual_valid:
        for r,d in enumerate(sol.row_dual):
            lam=Fraction(max(0.,-d)).limit_denominator(10**7)
            if not lam:continue
            multipliers.append((r,lam.numerator,lam.denominator));bound+=lam
            lo,hi=A.indptr[r:r+2]
            for j,a in zip(A.indices[lo:hi],A.data[lo:hi]):
                if not float(a).is_integer() or not float(b[r]).is_integer():raise ValueError('Expected integer rows')
                residual[int(j)]-=lam*int(a)/int(b[r])
    bound+=sum(max(Fraction(0),v) for v in residual)
    y=np.asarray(sol.col_value) if sol.value_valid else np.zeros(len(p))
    return bound,y,dict(status=status,multipliers=multipliers,exact_bound=[bound.numerator,bound.denominator])


def optimize_axis(C,lengths,groups,objective,rounds=16):
    """SLP coordinate step via pattern separation; exact DP repairs any timeout.

    Restricted LP feasibility alone is NOT a valid scale. Quantized weights are
    divided by their exact maximum feasible group-pattern load before use.
    """
    n=len(lengths);patterns=[];last=None
    if max(objective,default=0)<=0:return None
    for step in range(rounds):
        A=np.zeros((len(patterns),n))
        for r,pat in enumerate(patterns):A[r,pat]=1
        sol,_=_highs(objective,csr_matrix(A),np.ones(len(patterns)),.5)
        if not sol.value_valid:break
        w=checked(max(0,min(10000,math.floor(10000*v))) for v in sol.col_value)
        cap,pat=group_dp(C,lengths,w,groups,witness=True)
        if cap:last=normalize(w,cap,f'SLP:round{step+1}')
        if cap<=10000 or tuple(pat) in patterns:break
        patterns.append(tuple(pat))
    return last


def initial_pools(C,dims):
    from .packing_bound_stack import axis
    return [axis(c,dims[:,k],'rounding',True) for k,c in enumerate(C)]


def expand_pools(C,items,owners,dims,pools,family,y):
    if family=='continue':return [list(pool) for pool in pools]
    groups=[np.flatnonzero(owners==i) for i in range(len(items))]
    profits=[float(p) for _,p in items];out=[]
    for k,c in enumerate(C):
        s=dims[:,k];raw=list(pools[k]);new=[]
        if family in ('fs20','fs40'):
            new=[fs_map(c,s,j) for j in range(21 if family=='fs20' else 41)]
        elif family=='ccm1':new=ccm1_scales(c,s,groups)
        elif family=='lifting':
            from .packing_bound_stack import axis
            old=axis(c,s,'rounding',True)
            seeds=[fs_map(c,s,j) for j in (0,1,2,4)]
            seeds+=sorted(old,key=lambda m:-float(np.dot(y,m[0]/m[1])))[:2]
            order=sorted(range(len(items)),key=lambda i:(-profits[i],i))
            for a,seed in enumerate(seeds):
                for rev in (False,True):
                    v=lift(c,s,seed,groups,order[::-1] if rev else order,f'lift:{a}:{rev}')
                    if v:new.append(v)
        elif family=='covers':new=cover_scales(c,s,groups,profits)
        elif family=='phi_composed':
            # Finite rational threshold screen. No claim of complete DFF coverage.
            for q in (2,3,4):
                for p in range(1,(c*q+1)//2):
                    K=c*q//p
                    w=[K-(c-int(t))*q//p if 2*t>c else int(t*q>=p) for t in s]
                    new.append(normalize(w,K,f'phi:{p}/{q}'))
            seeds=sorted(raw,key=lambda m:-float(np.dot(y,m[0]/m[1])))[:4]
            for w,b,label in seeds:
                for j in (1,2,4):
                    z=fs_map(b,w,j);new.append((z[0],z[1],f'compose:FS{j}:{label}'))
        elif family=='slp':
            out.append(raw);continue
        else:raise ValueError(family)
        out.append(frontier(raw+[m for m in new if m is not None]))
    if family=='slp':
        # Coordinate ascent starting from a high-load existing triplet.
        triplet=[max(pool,key=lambda m:float(np.dot(y,m[0]/m[1]))) for pool in out]
        for cycle in range(2):
            for k,c in enumerate(C):
                objective=y.copy()
                for j in range(3):
                    if j!=k:objective*=triplet[j][0]/triplet[j][1]
                m=optimize_axis(c,dims[:,k],groups,objective)
                if m is not None:
                    if np.dot(objective,m[0]/m[1])+1e-10 >= np.dot(objective,triplet[k][0]/triplet[k][1]):triplet[k]=m
                    out[k]=frontier(out[k]+[m])
    return out


def separate_products(pools,y,limit=256):
    """Find violated mixed products numerically; construct chosen rows exactly.

    Selection tolerances can miss cuts but cannot invalidate a returned row.
    Multiplication uses Python ints before conversion, preventing int64 wrap.
    """
    if any(not p for p in pools):return []
    f=[np.array([w/b for w,b,_ in pool]) for pool in pools]
    scores=np.empty((len(f[0]),len(f[1]),len(f[2])))
    # Unoptimized einsum uses NumPy's scalar loops, not a threaded BLAS backend.
    for i,a in enumerate(f[0]):scores[i]=np.einsum('bj,cj,j->bc',f[1],f[2],y*a,optimize=False)
    ids=np.flatnonzero(scores.ravel()>1+1e-8)
    ids=sorted(ids,key=lambda i:(-scores.ravel()[i],int(i)))[:limit]
    rows=[];seen=set()
    for index in ids:
        ijk=np.unravel_index(index,scores.shape)
        factors=[pools[k][i] for k,i in enumerate(ijk)]
        row=[math.prod(int(f[0][j]) for f in factors) for j in range(len(y))]
        b=math.prod(f[1] for f in factors)
        item=normalize(row,b,'product')
        if item is None:continue
        w,b,_=item;key=(b,w.tobytes())
        if key not in seen:rows.append((w,b));seen.add(key)
    return rows


def append_rows(A,b,rows):
    if not rows:return A,b
    return vstack([A,csr_matrix(np.array([w for w,_ in rows],dtype=float))],format='csr'),np.r_[b,[c for _,c in rows]]


def strengthen(C,items,owners,dims,p,A,b,families=DEFAULT_FAMILIES,progress=None,deadline=None):
    """Cumulative small root separation; retain all original rows.

    Finite limits make this a named configuration, not complete product closure.
    Timed integrated runs charge all construction/root work to their deadline.
    """
    from .packing_bounds_backend import native_enabled
    if native_enabled():
        from .native_packing_bounds import strengthen as native_strengthen
        return native_strengthen(C, items, owners, dims, p, A, b, families, progress, deadline)
    started=time.perf_counter();pools=initial_pools(C,dims);stages=[]
    remaining=lambda: 5. if deadline is None else max(.001,min(5.,deadline-time.perf_counter()))
    upper,y,cert=certified_lp(p,A,b,seconds=remaining())
    baseline=dict(exact_lp_upper=[upper.numerator,upper.denominator],certificate=cert,rows=A.shape[0])
    for family in families:
        if deadline is not None and time.perf_counter()>=deadline:break
        before=time.perf_counter();oldrows=A.shape[0]
        if progress:progress(dict(phase='building',detail=f'candidate {family}'))
        pools=expand_pools(C,items,owners,dims,pools,family,y)
        for _ in range(2):
            if deadline is not None and time.perf_counter()>=deadline:break
            rows=separate_products(pools,y)
            if not rows:break
            A,b=append_rows(A,b,rows)
            bound,y,newcert=certified_lp(p,A,b,seconds=remaining())
            if bound<upper:upper,cert=bound,newcert
        stages.append(dict(family=family,added_rows=A.shape[0]-oldrows,axis_maps=list(map(len,pools)),
                           exact_lp_upper=[upper.numerator,upper.denominator],certificate=cert,
                           rows=A.shape[0],seconds=time.perf_counter()-before))
    return A,b,dict(version=VERSION,families=list(families),stages=stages,seconds=time.perf_counter()-started,
                   baseline=baseline,root_lp_certificate=cert,exact_lp_upper=[upper.numerator,upper.denominator])


def exact_volume_upper(C,items):
    """Exact 0-1 profit-index DP when affordable; exact fractional fallback."""
    from .packing_bounds_backend import native_enabled
    if native_enabled():
        from .native_packing_bounds import exact_volume_upper as native_volume
        return native_volume(C, items)
    if not all(float(p).is_integer() and p>=0 for _,p in items):raise ValueError('Integer profits required')
    V=math.prod(C);total=sum(int(p) for _,p in items)
    if total<=2_000_000 and V+max((math.prod(d) for d,_ in items),default=0)<2**62:
        dp=np.full(total+1,V+1,dtype=np.int64);dp[0]=0;high=0
        for d,p in items:
            p=int(p)
            if not p:continue
            dp[p:high+p+1]=np.minimum(dp[p:high+p+1],dp[:high+1]+math.prod(d));high+=p
        return int(np.flatnonzero(dp<=V)[-1]),'exact 0-1 volume DP'
    remaining=V;value=Fraction(0)
    for volume,profit in sorted(((math.prod(d),int(p)) for d,p in items),key=lambda q:Fraction(q[1],q[0]),reverse=True):
        used=min(volume,remaining);value+=Fraction(profit*used,volume);remaining-=used
        if not remaining:break
    return value.numerator//value.denominator,'exact fractional volume fallback'
