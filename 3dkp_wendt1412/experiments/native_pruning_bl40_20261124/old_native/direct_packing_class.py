"""Native partial packing-class search inspired by Fekete/Schepers/van der Veen.

Direct implication-class decomposition, weighted DAG paths, C4 propagation,
P3 propagation, sufficient greedy clique propagation, and indistinguishable
edge symmetry. No auxiliary CP-SAT solves. This version omits conservative-scale
node strengthening and uses greedy (sound but incomplete) Avoid_cliques checks.
"""
import ctypes
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile
import time
from packing_class_oracle import validate_witness
from metaheuristics import Placement

STATS = ['nodes','edge_fixes','c4_forces','c4_prunes','clique_forces',
         'clique_prunes','comparability_checks','comparability_failures',
         'capacity_obstructions','c4_obstructions','symmetry_exclusions','max_frontier']
ROTATION_STATS = ['orientation_branches','orientations_removed','fixed_orientation_witnesses','orientation_prunes']

@lru_cache(None)
def library():
    source = Path(__file__).with_name('native_packing_class.cpp')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    output = Path(tempfile.gettempdir())/f'packing_class_{digest}.so'
    if not output.exists():
        tmp=output.with_suffix('.building.so')
        subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(tmp)],check=True,capture_output=True,text=True)
        tmp.replace(output)
    lib=ctypes.CDLL(str(output))
    lib.pc_solve.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_int64),ctypes.c_double,ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_uint64)]
    lib.pc_solve.restype=ctypes.c_int
    lib.pc_solve_rot.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_int64),ctypes.c_double,ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_uint64)]
    lib.pc_solve_rot.restype=ctypes.c_int
    lib.pc_orient.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_uint64)]
    lib.pc_orient.restype=ctypes.c_int
    return lib


def orient_graph(rows):
    n=len(rows);out=(ctypes.c_uint64*n)()
    result=library().pc_orient(n,(ctypes.c_uint64*n)(*rows),out)
    if result<0:raise RuntimeError('Invalid transitive orientation from native code')
    return list(out) if result else None


def direct_packing_class_oracle(instance,customers,container,time_limit=30,workers=1,
                                seed=0,allow_rotations=None,stats=None,stop_callback=None):
    allow_rotations=instance.get('allow_rotations',False) if allow_rotations is None else bool(allow_rotations)
    if workers!=1:raise ValueError('Direct packing-class implementation is single-worker')
    # Compile/load outside per-query timing; benchmark warms this explicitly.
    lib=library();start=time.monotonic();ids=sorted(customers)
    dims=[tuple(instance['items'][i]) for i in ids];n=len(ids)
    if n>64:raise ValueError('At most 64 boxes supported')
    if any(v<=0 or int(v)!=v or v>2**50 for row in [*dims,container] for v in row):
        raise ValueError('Positive integer lengths <= 2**50 required')
    info=stats if stats is not None else {}
    info.update({k:0 for k in STATS+ROTATION_STATS})
    def done(status,boxes=None):
        info['seconds']=time.monotonic()-start
        return status,boxes
    if time_limit<=0 or (stop_callback and stop_callback()):return done('UNKNOWN')
    if n==0:return done('FEASIBLE',[])
    fit_dims=[tuple(sorted(d)) for d in dims] if allow_rotations else dims
    fit_container=sorted(container) if allow_rotations else container
    if sum(math.prod(d) for d in dims)>math.prod(container) or any(d[a]>fit_container[a] for d in fit_dims for a in range(3)):
        return done('INFEASIBLE')
    d=(ctypes.c_int64*(3*n))(*(x for row in dims for x in row))
    c=(ctypes.c_int64*3)(*container);p=(ctypes.c_int64*(3*n))();counts=(ctypes.c_uint64*16)()
    remaining=max(0.,time_limit-(time.monotonic()-start))
    if allow_rotations:
        chosen=(ctypes.c_int64*(3*n))()
        code=lib.pc_solve_rot(n,d,c,remaining,p,chosen,counts)
        packed_dims=[tuple(chosen[3*k+a] for a in range(3)) for k in range(n)]
    else:
        code=lib.pc_solve(n,d,c,remaining,p,counts)
        packed_dims=dims
    info.update(dict(zip(STATS+ROTATION_STATS,counts)))
    if code==-2:raise RuntimeError('Native packing-class internal consistency failure')
    if code==-1:return done('UNKNOWN')
    if code==0:return done('INFEASIBLE')
    boxes=[Placement(i,tuple(p[3*k+a] for a in range(3)),packed_dims[k]) for k,i in enumerate(ids)]
    validate_witness(instance,ids,container,boxes,allow_rotations=allow_rotations)
    return done('FEASIBLE',boxes)
