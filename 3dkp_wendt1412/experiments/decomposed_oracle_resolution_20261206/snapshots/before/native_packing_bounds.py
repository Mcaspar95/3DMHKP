"""Thin data-marshalling interface to the C++/GMP bound engine.

No bound-generation or certificate arithmetic is implemented here. NumPy/SciPy
are used only to expose arrays in the application's existing API.
"""
from pathlib import Path
import importlib.util
import math
import time
from fractions import Fraction
import numpy as np
from scipy.sparse import csr_matrix
import highspy._core
import _native_bounds as core
core.initialize(highspy._core.__file__)
DEFAULT_FAMILIES=('fs20','fs40','lifting','covers','phi_composed')

def _matrix(csr,n):
    data,indices,indptr,b=csr
    return csr_matrix((data,indices,indptr),shape=(len(b),n)),np.asarray(b)

def _csr(A,b):
    A=csr_matrix(A,copy=True)
    A.sum_duplicates()
    return A.data,A.indices.astype(np.int64),A.indptr.astype(np.int64),np.asarray(b),A.shape[1]

def build(C,items,rotate,stage,progress=None,candidate_families=None,deadline=None):
    if progress:progress({'phase':'building','detail':'native C++ bound stack'})
    result=core.build(C,items,rotate,stage,list(DEFAULT_FAMILIES if candidate_families is None else candidate_families),math.inf if deadline is None else max(0,deadline-time.perf_counter()))
    p=np.asarray(result['p']);A,b=_matrix(result['csr'],len(p))
    return p,A,b,result['metadata']

def strengthen(C,items,owners,dims,p,A,b,families=DEFAULT_FAMILIES,progress=None,deadline=None):
    if progress:progress({'phase':'building','detail':'native C++ conservative scales'})
    csr,meta=core.strengthen(C,items,owners,dims,p,_csr(A,b),list(families),math.inf if deadline is None else max(0,deadline-time.perf_counter()))
    A,b=_matrix(csr,len(p))
    return A,b,meta

def certified_lp(p,A,b,seconds=5):
    pair,y,cert=core.certified_lp(p,_csr(A,b),seconds)
    return Fraction(*pair),np.asarray(y),cert

def exact_volume_upper(C,items):return core.exact_volume(C,items)

def run_bound(payload,method='Volume',mode='Integer (binary)',time_limit=10,progress=None):
    from packing_bounds import METHODS,MODES
    if method not in METHODS or mode not in MODES:raise ValueError('Unknown bound method or variable mode')
    if progress:progress({'phase':'building','detail':'native C++ bound computation'})
    def forward(event):
        if 'fallback' in event:
            event['fallback'].update(method=method,mode=mode,rotations=payload['allow_rotations'],excluded=payload['excluded'],name=payload['name'])
        progress(event)
    result=core.run(payload['container'],payload['items'],payload['allow_rotations'],METHODS[method],mode==MODES[0],time_limit,list(DEFAULT_FAMILIES),forward if progress else None)
    result.update(method=method,mode=mode,rotations=payload['allow_rotations'],excluded=payload['excluded'],name=payload['name'])
    return result


def orientations_for_model(C,items,rotate):
    owners,dims=core.orientations(C,items,rotate)
    return np.asarray(owners,dtype=int),np.asarray(dims,dtype=np.int64)


def cp_rows(A,b,owners):
    """Exact integer row reduction for a CP model with at-most-one owner groups."""
    csr,stats=core.cp_rows(_csr(A,b),list(map(int,owners)))
    A,b=_matrix(csr,A.shape[1])
    return A.astype(np.int64),b.astype(np.int64),stats
