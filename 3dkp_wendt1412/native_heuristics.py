"""Native geometry kernels; Python reference paths remain available for validation."""
import ctypes as ct
import math
import os
from pathlib import Path
import time
from native_build import library


class Box(ct.Structure):
    _fields_ = [('item', ct.c_int), ('p', ct.c_double * 3), ('d', ct.c_double * 3)]


class Triple(ct.Structure):
    _fields_ = [(name,ct.c_int) for name in ("item","x","y","z")]


def doubles(values):
    values = tuple(values)
    return (ct.c_double * len(values))(*values)


def boxes(values, extra=0):
    out = (Box * (len(values) + extra))()
    for i, p in enumerate(values):
        out[i].item = i  # Only uniqueness is needed; avoids customer-ID narrowing.
        out[i].p[:] = p.position; out[i].d[:] = p.dims
    return out


def point(p):
    return tuple(int(v) if v.is_integer() else v for v in p)


class Kernels:
    def __init__(self):
        self.lib = ct.CDLL(str(library(Path(__file__).with_suffix('.c'))))
        ip, dp, bp = ct.POINTER(ct.c_int), ct.POINTER(ct.c_double), ct.POINTER(Box)
        self.lib.nh_overlap.argtypes = [ct.c_int,bp,ct.POINTER(ct.c_ubyte),ct.c_double]
        self.lib.nh_overlap.restype = ct.c_double
        self.lib.nh_compact.argtypes = [ct.c_int,bp,ip]
        self.lib.nh_fill.argtypes = [ct.c_int,ip,dp,dp,dp,ip,ct.c_double,ct.c_double,ct.c_int,bp]
        self.lib.nh_insert.argtypes = [ct.c_int,bp,ct.c_int,dp,ct.c_int,dp,dp,ct.c_double,dp]
        self.lib.nh_triple.argtypes = [ct.c_int,ip,ip,ip,ip,ct.POINTER(ct.c_ubyte),ip,ip,ct.POINTER(Triple)]

    @staticmethod
    def supported(packing, dimensions=()):
        # Integer geometry outside exact double range retains the reference path.
        values = [v for p in packing for v in (*p.position,*p.dims)]
        values.extend(v for d in dimensions for v in d)
        return all(math.isfinite(v) and abs(v) <= 2**14 for v in values)

    def overlap(self, packing, initial=0.):
        data=boxes(packing);hit=(ct.c_ubyte*len(packing))()
        value=self.lib.nh_overlap(len(packing),data,hit,initial)
        return value,{p.customer for p,h in zip(packing,hit) if h}

    def compact(self, packing, axes):
        from dataclasses import replace
        data=boxes(packing)
        if self.lib.nh_compact(len(packing),data,(ct.c_int*3)(*axes))<0:raise MemoryError()
        return [replace(p,position=point(b.p)) for p,b in zip(packing,data)]

    def fill(self, indices, state, vehicle, packing, decoder):
        from metaheuristics import Placement
        data=boxes(packing,len(indices));offset=len(packing)
        ids=(ct.c_int*len(indices))(*(offset+i for i in range(len(indices))))
        dims=[decoder.choices[i][state.orientations[i]] for i in indices]
        instance=decoder.instance;weights=instance.get('weights',{})
        ws=[weights.get(decoder.customers[i],0.) for i in indices]
        capacity=instance.get('weight_capacity')
        count=self.lib.nh_fill(len(indices),ids,doubles(v for d in dims for v in d),doubles(ws),
            doubles(instance['vehicles'][vehicle]),(ct.c_int*3)(*state.axes[vehicle-1]),
            -1 if capacity is None else capacity,sum(weights.get(p.customer,0.) for p in packing),offset,data)
        if count<0:raise MemoryError()
        for b in data[offset:count]:
            packing.append(Placement(decoder.customers[indices[b.item-offset]],point(b.p),point(b.d)))
        return packing

    def insert(self, packing, points, orientations, container, deadline):
        data=boxes(packing);out=(ct.c_double*6)()
        found=self.lib.nh_insert(len(packing),data,len(points),doubles(v for p in points for v in p),
            len(orientations),doubles(v for d in orientations for v in d),doubles(container),
            max(0,deadline-time.monotonic()),out)
        return (point(out[:3]),point(out[3:])) if found else None

    def prepare_triples(self, choices):
        return PreparedTriples(self.lib, choices)


class PreparedTriples:
    def __init__(self, lib, choices):
        self.lib=lib;self.n=len(choices);self.choices=choices
        self.counts=(ct.c_int*self.n)(*map(len,choices))
        self.options=(ct.c_int*(18*self.n))(*(v for opts in choices for d in [*opts,*([(0,0,0)]*(6-len(opts)))] for v in d))

    def decode(self, genome, active, evaluation_order=None):
        n=self.n
        if len(genome)!=4 or any(len(s)!=n for s in genome):raise ValueError('Invalid sequence-triple lengths')
        if any(min(s)<0 or max(s)>=n for s in genome[:3]):raise ValueError('Invalid sequence-triple index')
        orientations=[o % self.counts[i] for i,o in enumerate(genome[3])]
        arrays=[(ct.c_int*n)(*s) for s in (*genome[:3],orientations)];output=(Triple*n)()
        count=self.lib.nh_triple(n,*arrays,(ct.c_ubyte*n)(*active),self.counts,self.options,output)
        if count==-2:raise ValueError('Sequence triples must be permutations')
        if count<0:raise MemoryError()
        ordered=[b.item for b in output[:count]]
        dims={i:self.choices[i][orientations[i]] for i in ordered}
        if evaluation_order is not None:dims={i:dims[i] for i in evaluation_order(ordered)}
        return ordered,dims,{b.item:(b.x,b.y,b.z) for b in output[:count]}


BACKEND=None
if os.environ.get('PACKING_PYTHON_REFERENCE') != '1':
    try:
        BACKEND=Kernels()
    except (OSError, RuntimeError, __import__('subprocess').CalledProcessError):
        pass  # The unchanged reference paths also support machines without cc.
