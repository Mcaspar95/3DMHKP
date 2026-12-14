"""Rotation-safe implementations of published conservative-scale ideas.

FS04: Fekete & Schepers (2004), Proposition 3 and conservative-scale products.
BKRS13: Belov, Kartak, Rohling & Scheithauer (2013), greedy maximization,
author manuscript section 3.3, equation (24). We adapt its binary knapsack
subproblem to multiple-choice groups (one orientation per physical item).
These are our implementations/adaptations, not the authors' software/results.
"""
import csv
import itertools
import math
import time
from fractions import Fraction
from pathlib import Path

import highspy
import numpy as np
from ortools.sat.python import cp_model
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    rows = list(csv.reader(Path(path).open()))
    C = tuple(map(int, rows[0][1:4]))
    items = []
    for row in rows[1:]:
        if row:
            items.extend([(tuple(map(int, row[2:5])), int(row[5]))] * int(row[6]))
    assert all(all(a <= b for a, b in zip(sorted(d), sorted(C))) for d, _ in items)
    owners, dims = [], []
    for i, (d, p) in enumerate(items):
        for o in sorted(set(itertools.permutations(d))):
            if all(s <= c for s, c in zip(o, C)):
                owners.append(i)
                dims.append(o)
    return C, items, np.asarray(owners), np.asarray(dims)


def volume_ip(C, items):
    """Exact integer-profit DP: minimum volume achieving each profit."""
    V = math.prod(C)
    dp = np.full(sum(p for _, p in items) + 1, V + 1, dtype=np.int64)
    dp[0] = 0
    high = 0
    for d, p in items:
        if p:
            dp[p:high+p+1] = np.minimum(dp[p:high+p+1], dp[:high+1] + math.prod(d))
            high += p
    return int(np.flatnonzero(dp <= V)[-1])


def fs_map(C, lengths, k):
    s = np.asarray(lengths, dtype=np.int64)
    if k == 0:
        return s.copy(), int(C)
    # Exact representation of u^(k)(s/C); no floating breakpoints.
    num = np.where(((k+1)*s) % C == 0, k*s, (((k+1)*s)//C)*C)
    cap = k*C
    g = math.gcd(cap, *map(int, num))
    return num//g, cap//g


def group_dp(C, lengths, weights, groups, exclude=None):
    """Exact multiple-choice knapsack, at most one orientation per item.

    dp[c] is maximum weight with original axis length at most c.
    Each update reads the previous group's array (never an in-place source).
    """
    dp = np.zeros(C+1, dtype=np.int64)
    for i, js in enumerate(groups):
        if i == exclude:
            continue
        nxt = dp.copy()
        options = {}
        for j in js:
            s, w = int(lengths[j]), int(weights[j])
            options[s] = max(w, options.get(s, 0))
        for s, w in options.items():
            if s <= C:
                nxt[s:] = np.maximum(nxt[s:], dp[:C+1-s] + w)
        dp = nxt
    return dp


def lift(C, lengths, weights, cap, groups, order):
    """Group-safe version of BKRS13 eq. (24), with exact DP verification."""
    w = np.asarray(weights, dtype=np.int64).copy()
    # First reduce the RHS to the exact achievable transformed axis load.
    cap = int(group_dp(C, lengths, w, groups)[C])
    if cap == 0:
        return w, cap
    for i in order:
        rest = group_dp(C, lengths, w, groups, exclude=i)
        js = groups[i]
        improved = cap - rest[C-lengths[js]]
        assert np.all(improved >= w[js])
        w[js] = improved  # alternatives in one group are mutually exclusive
    assert int(group_dp(C, lengths, w, groups)[C]) <= cap
    g = math.gcd(cap, *map(int, w))
    return w//g, cap//g


def maps(C, items, owners, dims, lifted=False, kmax=20):
    groups = [np.flatnonzero(owners == i) for i in range(len(items))]
    result, certs = [], []
    for axis, c in enumerate(C):
        raw = [(*fs_map(c, dims[:, axis], k), f'FS04_k{k}') for k in range(kmax+1)]
        if lifted:
            profit_order = sorted(range(len(items)), key=lambda i: (-items[i][1], i))
            for k in (0, 1, 2, 4):
                start, cap = fs_map(c, dims[:, axis], k)
                for reverse in (False, True):
                    order = profit_order[::-1] if reverse else profit_order
                    w, b = lift(c, dims[:, axis], start, cap, groups, order)
                    if b:
                        label = f'BKRS13_group_lift_k{k}_reverse{reverse}'
                        raw.append((w, b, label))
                        certs.append(dict(axis=axis, label=label, weights=w.tolist(), capacity=b,
                                          max_axis_load=int(group_dp(c, dims[:, axis], w, groups)[c])))
        # Remove duplicates and exactly dominated maps; all coefficients nonnegative.
        frontier = []
        for w, b, label in raw:
            if any(np.all(u.astype(object)*b >= w.astype(object)*d) for u,d,_ in frontier):
                continue
            frontier = [(u,d,l) for u,d,l in frontier
                        if not np.all(w.astype(object)*d >= u.astype(object)*b)]
            frontier.append((w, b, label))
        result.append(frontier)
    return result, certs


def rows_from_maps(C, items, owners, dims, axis_maps):
    V = math.prod(C)
    volume = np.prod(dims, axis=1)
    rows = [(volume, V)]
    seen = set()
    for factors in itertools.product(*axis_maps):
        w = np.prod([a for a,b,l in factors], axis=0, dtype=np.int64)
        b = math.prod(b for a,b,l in factors)
        assert b < 2**53 and max(map(int,w),default=0) < 2**53
        if np.all(w.astype(object)*V <= volume.astype(object)*b):
            continue
        g = math.gcd(b,*map(int,w))
        w,b = w//g,b//g
        key = (b,w.tobytes())
        if key not in seen:
            seen.add(key)
            rows.append((w,b))
    for i in range(len(items)):
        rows.append(((owners == i).astype(np.int64),1))
    return rows


def lp_certificate(p, rows):
    """HiGHS finds multipliers; Fraction arithmetic certifies the resulting UB.

    For any nonnegative lambda, p*y <= lambda*b + sum(max(0,p-A^T lambda))
    for 0<=y<=1. Thus solver tolerances cannot invalidate this certificate.
    """
    A = csr_matrix(np.array([w / b for w,b in rows]))
    h = highspy.Highs()
    for key,value in [('output_flag',False),('threads',1),('time_limit',10.0)]:
        assert h.setOptionValue(key,value) != highspy.HighsStatus.kError
    n = len(p)
    h.addCols(n,-p.astype(float),np.zeros(n),np.ones(n),0,
              np.zeros(n+1,dtype=np.int32),np.array([],dtype=np.int32),np.array([],dtype=float))
    h.addRows(A.shape[0],np.full(A.shape[0],-np.inf),np.ones(A.shape[0]),A.nnz,
              A.indptr.astype(np.int32),A.indices.astype(np.int32),A.data)
    h.run()
    sol = h.getSolution()
    if not sol.dual_valid:
        trivial=int(sum(p))
        return trivial,dict(status=str(h.getModelStatus()),multipliers=[],exact_bound=[trivial,1])
    residual = [Fraction(int(v)) for v in p]
    bound = Fraction(0)
    multipliers = []
    for r,dual in enumerate(sol.row_dual):
        lam = Fraction(max(0.,-dual)).limit_denominator(10**7)
        if not lam:
            continue
        w,b = rows[r]
        bound += lam
        for j in np.flatnonzero(w):
            residual[j] -= lam*int(w[j])/b
        multipliers.append([r,lam.numerator,lam.denominator])
    bound += sum(max(Fraction(0),v) for v in residual)
    return bound.numerator//bound.denominator,dict(status=str(h.getModelStatus()),
        multipliers=multipliers,exact_bound=[bound.numerator,bound.denominator])


def solve(items, owners, rows, fallback, seconds=5):
    start = time.perf_counter()
    p = np.array([items[int(i)][1] for i in owners],dtype=np.int64)
    lp, certificate = lp_certificate(p,rows)
    upper = min(fallback,lp)
    model = cp_model.CpModel()
    y = [model.new_bool_var(f'o{j}') for j in range(len(p))]
    for w,b in rows:
        model.add(sum(int(w[j])*y[int(j)] for j in np.flatnonzero(w)) <= b)
    objective = sum(int(p[j])*y[j] for j in range(len(p)))
    model.add(objective <= upper)
    model.maximize(objective)
    assert not model.validate(),model.validate()
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(model)
    assert status in (cp_model.OPTIMAL,cp_model.FEASIBLE,cp_model.UNKNOWN)
    raw = solver.best_objective_bound
    # Use the LP certificate if CP-SAT has not initialized a useful bound.
    if status != cp_model.UNKNOWN or raw > 0:
        upper = min(upper, math.ceil(raw))
    primal = round(solver.objective_value) if status in (cp_model.OPTIMAL,cp_model.FEASIBLE) else None
    assert primal is None or primal <= upper
    return dict(upper_bound=upper,lp_upper_bound=lp,relaxation_primal=primal,
                status=solver.status_name(status),seconds=time.perf_counter()-start,
                cp_seconds=solver.wall_time,rows=len(rows),variables=len(p),
                lp_certificate=certificate,cp_global_bound=raw,workers=1)
