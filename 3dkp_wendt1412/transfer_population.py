"""Matched GPU-resident and native CPU populations of independent transfer chains.

The two backends share integer proposal/acceptance code. This port uses xorshift32,
Q12 normalized-excess sampling, and a Q10 Metropolis lookup, not Python random.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
import hashlib
from itertools import combinations
import math
from pathlib import Path
import platform
import random
import shutil
import subprocess
import tempfile

from critical_triple_sa import ranks_of, relation
from mlx_graph import encode_states
from native_graph import NativeGraph

FIELDS = ('rng','score','best','steps','accepted','cycles','guided','transfers','errors','best_step')


@lru_cache(maxsize=1)
def acceptance_table():
    return tuple(min(2**32-1,int((2**32)*math.exp(-i/1024))) for i in range(65536))


def initial_population(instance, chains=512, seed=1):
    if instance['m']!=1 or instance.get('gamma',0)!=0 or instance.get('weight_capacity') is not None:
        raise ValueError('Single container, no routing or weight constraints required')
    ids=sorted(instance['items']);dims=[tuple(instance['items'][i]) for i in ids]
    profits=[instance['revenues'][i] for i in ids];cap=instance['vehicles'][1];n=len(ids)
    if not 1<=n<=128 or chains<1:raise ValueError('Prototype requires 1..128 boxes and positive chain count')
    if any(not math.isfinite(x) or x!=int(x) or x<0 for x in [*profits,*cap]) or min(cap)<=0:
        raise ValueError('Require nonnegative integer profits and positive integer container sizes')
    if max(cap)>=2**31:
        raise ValueError('Container sizes must fit int32')
    if sum(profits)>=2**31 or .05*sum(profits)*1024>=2**32:
        raise ValueError('Profit/temperature overflow')
    encode_states(dims,[[(i,j,0) for i,j in combinations(range(n),2)]])
    if 3*(n+1)*max(max(d) for d in dims)*4096>=2**31:
        raise ValueError('Dimensions exceed prototype fixed-point excess range')
    dims=[list(map(int,d)) for d in dims];profits=list(map(int,profits));cap=list(map(int,cap))
    states=[];positions=[];meta=[];seeds=[]
    for chain in range(chains):
        chain_seed=seed*1000003+chain
        rng=random.Random(chain_seed);seq=[]
        for _ in range(3):
            order=list(range(n));rng.shuffle(order);seq.append(order)
        rank=ranks_of(seq);edges=[relation(rank,i,j) for i,j in combinations(range(n),2)]
        graph=NativeGraph(n,dict(enumerate(dims)),edges)
        try:pos=[[int(v) for v in row] for row in graph.decode()]
        finally:graph.close()
        score=sum(profits[i] for i in range(n) if all(pos[i][a]+dims[i][a]<=cap[a] for a in range(3)))
        meta.append([rng.getrandbits(32) or 1,score,score,0,0,0,0,0,0,0])
        states.append(edges);positions.append(pos);seeds.append(chain_seed)
    matrices=encode_states(dims,states)
    return dict(n=n,chains=chains,seed=seed,chain_seeds=seeds,ids=ids,dims=dims,profits=profits,cap=cap,
                adj=matrices,pos=positions,best_adj=matrices,best_pos=positions,meta=meta)


def _flatten(data):
    return [v for block in data for row in block for v in row]


@lru_cache(maxsize=1)
def _cpu_library():
    root=Path(__file__).parent
    source=root/'native_transfer_population.c';header=root/'transfer_population_core.h'
    digest=hashlib.sha256(source.read_bytes()+header.read_bytes()+platform.platform().encode()).hexdigest()[:20]
    suffix='.dylib' if platform.system()=='Darwin' else '.so'
    dest=Path(tempfile.gettempdir())/f'3dkp-population-{digest}{suffix}'
    if not dest.exists():
        cc=shutil.which('cc')
        if not cc:raise RuntimeError('C compiler required')
        with tempfile.TemporaryDirectory(prefix='3dkp-pop-build-') as folder:
            staged=Path(folder)/('population'+suffix)
            subprocess.run([cc,'-O3','-std=c99','-shared','-fPIC','-ffp-contract=off',str(source),'-o',str(staged)],check=True,capture_output=True)
            staged.replace(dest)
    lib=ctypes.CDLL(str(dest));ip=ctypes.POINTER(ctypes.c_int);up=ctypes.POINTER(ctypes.c_uint32)
    lib.tp_run.argtypes=[ctypes.c_int]*3+[ctypes.c_uint32]+[ip]*4+[up]+[ip]*3+[up,up,ctypes.c_int]
    lib.tp_run.restype=ctypes.c_int
    return lib


class _Shard:
    def __init__(self,initial,start,end):
        self.n=initial['n'];self.batch=end-start;self.lib=_cpu_library()
        self.arrays={}
        for key in ('adj','pos','best_adj','best_pos'):
            values=_flatten(initial[key][start:end]);self.arrays[key]=(ctypes.c_int*len(values))(*values)
        values=[v for row in initial['meta'][start:end] for v in row]
        self.meta=(ctypes.c_uint32*len(values))(*values)
        ds=[v for row in initial['dims'] for v in row]
        self.dims=(ctypes.c_int*len(ds))(*ds)
        self.profits=(ctypes.c_int*self.n)(*initial['profits']);self.cap=(ctypes.c_int*3)(*initial['cap'])
        self.acceptance=(ctypes.c_uint32*65536)(*acceptance_table())
    def advance(self,steps,temperature):
        schedule=getattr(self,"schedule",None)
        if self.lib.tp_run(self.n,self.batch,steps,temperature,*[self.arrays[k] for k in ('adj','pos','best_adj','best_pos')],self.meta,self.dims,self.profits,self.cap,self.acceptance,schedule,len(schedule) if schedule is not None else 0):
            raise RuntimeError('Native population arguments invalid')
    def snapshot(self):
        out={}
        for key,values in self.arrays.items():
            cols=self.n if 'adj' in key else 3
            out[key]=[[list(values[(b*self.n+i)*cols:(b*self.n+i+1)*cols]) for i in range(self.n)] for b in range(self.batch)]
        out['meta']=[list(self.meta[b*10:(b+1)*10]) for b in range(self.batch)]
        return out


class NativePopulation:
    def __init__(self,initial,workers=4):
        self.initial=initial;self.batch=initial['chains'];self.n=initial['n']
        workers=min(workers,self.batch)
        if workers<1:raise ValueError('Positive worker count required')
        self.pool=ThreadPoolExecutor(max_workers=workers)
        width=(self.batch+workers-1)//workers
        self.shards=[_Shard(initial,i,min(i+width,self.batch)) for i in range(0,self.batch,width)]
    def advance(self,steps,temperature=1):
        if not 0<temperature<2**32 or not 0<=steps<2**31:raise ValueError('Invalid block budget/temperature')
        futures=[self.pool.submit(s.advance,steps,temperature) for s in self.shards]
        for f in futures:f.result()
    def set_schedule(self,temperatures):
        values=validate_schedule(temperatures)
        for shard in self.shards:shard.schedule=(ctypes.c_uint32*len(values))(*values)
    def snapshot(self):
        out={key:[] for key in ('adj','pos','best_adj','best_pos','meta')}
        for shard in self.shards:
            for key,values in shard.snapshot().items():out[key].extend(values)
        return out
    def summary(self):
        meta=[list(s.meta[i*10:(i+1)*10]) for s in self.shards for i in range(s.batch)]
        return summarize(meta)
    def close(self):self.pool.shutdown()


def validate_schedule(temperatures):
    values=list(temperatures)
    if not values or any(not isinstance(t,int) or not 0<t<2**32 for t in values):
        raise ValueError("Schedule requires positive uint32 temperatures")
    return values


def annealing_schedule(total_profit,horizon):
    if horizon<1:raise ValueError("Positive annealing horizon required")
    temp0=max(1,round(.05*total_profit*1024))
    return [max(1,round(temp0*.002**(s/horizon))) for s in range(horizon+1)]


def summarize(meta):
    return dict(best=max(m[2] for m in meta),mean_best=sum(m[2] for m in meta)/len(meta),
                steps=sum(m[3] for m in meta),accepted=sum(m[4] for m in meta),cycles=sum(m[5] for m in meta),
                errors=sum(m[8] for m in meta))


@lru_cache(maxsize=1)
def _gpu_kernel():
    import mlx.core as mx
    root=Path(__file__).parent
    defines='''#define PC_INLINE inline
#define PC_UINT uint
#define PC_ULONG ulong
#define PC_READ const threadgroup
#define PC_TABLE const device
#define PC_WRITE device
#define PC_LOCAL threadgroup
'''
    return mx.fast.metal_kernel(name='resident_transfer_population',
        input_names=['adj','pos','best_adj','best_pos','meta','dims','profits','cap','acceptance','temperature'],
        output_names=['adj_out','pos_out','best_adj_out','best_pos_out','meta_out'],
        source=(root/'mlx_transfer_population.metal').read_text(),
        header=defines+(root/'transfer_population_core.h').read_text()+(root/'mlx_parallel_proposal.h').read_text())


class MLXPopulation:
    def __init__(self,initial,stage=4):
        if stage not in range(5):raise ValueError("Stage must be 0..4")
        self.stage=stage
        import mlx.core as mx
        if not mx.metal.is_available():raise RuntimeError('Metal device required')
        self.mx=mx;self.n=initial['n'];self.batch=initial['chains']
        self.width=max(32,1<<(3*self.n-1).bit_length())
        with mx.stream(mx.gpu):
            self.state=[mx.array(initial[k],dtype=mx.uint32 if k=='meta' else mx.int32)
                        for k in ('adj','pos','best_adj','best_pos','meta')]
            self.constants=[mx.array(initial[k],dtype=mx.int32) for k in ('dims','profits','cap')]
            self.constants.append(mx.array(acceptance_table(),dtype=mx.uint32))
            mx.eval(*self.state,*self.constants)
    def set_schedule(self,temperatures):
        with self.mx.stream(self.mx.gpu):
            self.schedule=self.mx.array(validate_schedule(temperatures),dtype=self.mx.uint32)
            self.mx.eval(self.schedule)
    def synchronize(self):
        self.mx.eval(*self.state)
    def advance(self,steps,temperature=1,synchronize=True):
        if not 0<temperature<2**32 or not 0<=steps<2**31:raise ValueError('Invalid block budget/temperature')
        if steps==0:return
        mx=self.mx
        with mx.stream(mx.gpu):
            schedule=getattr(self,"schedule",None)
            if schedule is None:schedule=mx.array([temperature],dtype=mx.uint32)
            self.state=_gpu_kernel()(inputs=self.state+self.constants+[schedule],
                template=[('N',self.n),('WIDTH',self.width),('STEPS',steps),('TEMP_COUNT',schedule.size),('STAGE',self.stage)],
                grid=(self.batch*self.width,1,1),threadgroup=(self.width,1,1),
                output_shapes=[a.shape for a in self.state],output_dtypes=[a.dtype for a in self.state])
            if synchronize:mx.eval(*self.state)
            else:mx.async_eval(*self.state)
    def snapshot(self):
        return {key:a.tolist() for key,a in zip(('adj','pos','best_adj','best_pos','meta'),self.state)}
    def summary(self):
        mx=self.mx
        with mx.stream(mx.gpu):
            m=self.state[4].astype(mx.uint64)
            stats=mx.stack([mx.max(m[:,2]),mx.sum(m[:,2]),mx.sum(m[:,3]),mx.sum(m[:,4]),mx.sum(m[:,5]),mx.sum(m[:,8])])
            best,total,steps,accepted,cycles,errors=stats.tolist()
        return dict(best=best,mean_best=total/self.batch,steps=steps,accepted=accepted,cycles=cycles,errors=errors)
    def close(self):pass
