"""Exact CP model preprocessing; bound generation remains in the bound engine."""
import hashlib
import json
import math
import numpy as np
from scipy.sparse import csr_matrix


def compact_rows(A, b, owners):
    from .packing_bounds_backend import native_enabled
    if native_enabled():
        from .native_packing_bounds import cp_rows
        return cp_rows(A, b, owners)
    # Explicit Python backend: the same integer transformation, no tolerances.
    A=csr_matrix(A,copy=True);A.sum_duplicates();A.sort_indices()
    kept={};trivial=duplicates=0
    for r in range(A.shape[0]):
        lo,hi=A.indptr[r:r+2];raw=A.data[lo:hi];cap=int(b[r])
        coeff=list(map(int,raw));indices=list(map(int,A.indices[lo:hi]))
        if cap!=b[r] or cap<=0 or any(a!=v or a<0 for a,v in zip(coeff,raw)):
            raise ValueError('Nonintegral or negative bound row')
        g=math.gcd(*coeff)
        if not g:trivial+=1;continue
        coeff=[a//g for a in coeff];cap//=g
        if sum(coeff)>=2**60:raise ValueError('CP row activity overflow')
        maxima={}
        for j,a in zip(indices,coeff):maxima[int(owners[j])]=max(maxima.get(int(owners[j]),0),a)
        if sum(maxima.values())<=cap:trivial+=1;continue
        key=tuple((j,a) for j,a in zip(indices,coeff) if a)
        if key in kept:kept[key]=min(kept[key],cap);duplicates+=1
        else:kept[key]=cap
    data=[];ix=[];ptr=[0];caps=[]
    for key,cap in kept.items():
        for j,a in key:ix.append(j);data.append(a)
        ptr.append(len(data));caps.append(cap)
    out=csr_matrix((np.array(data,dtype=np.int64),ix,ptr),shape=(len(caps),A.shape[1]))
    return out,np.array(caps,dtype=np.int64),dict(input_rows=A.shape[0],retained_rows=len(caps),
                 group_implied_rows=trivial,duplicate_or_weaker_rows=duplicates)


def model_input_hash(payload,A,b,owners,dims,initial,lower,upper,cumulative):
    # Hash the complete deterministic construction inputs, avoiding conversion
    # of millions of protobuf coefficients to text. This is not a proto hash.
    h=hashlib.sha256(b'packing geometry construction v2\0')
    spec=dict(container=payload['container'],items=payload['items'],rotate=payload['allow_rotations'],
              initial=initial,lower=lower,upper=upper,cumulative=cumulative,shape=A.shape)
    h.update(json.dumps(spec,sort_keys=True,separators=(',',':')).encode())
    for array in (A.indptr,A.indices,A.data,b,owners,dims):
        raw=np.asarray(array,dtype='<i8');h.update(str(raw.shape).encode());h.update(raw.tobytes())
    return h.hexdigest()
