"""Guided sequence-triple populations.

NativeTriplePopulation runs proposal, decoding, MT19937 and acceptance in C.
_TripleShard and TriplePopulation retain the original Python implementation
as a reference; production long benchmarks explicitly use NativeTriplePopulation.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import math
import random

from critical_triple_sa import propose
from metaheuristics import Decoder, _NATIVE_BACKEND

_SHARD=None

class _TripleShard:
    def __init__(self,instance,initial,start,end):
        if _NATIVE_BACKEND is None:raise RuntimeError('Native triple decoder required')
        self.decoder=Decoder(instance,allow_rotations=False)
        self.ids=self.decoder.customers;self.cap=instance['vehicles'][1]
        self.profits={i:instance['revenues'][c] for i,c in enumerate(self.ids)}
        self.states=[];self.schedule=[1]
        for b in range(start,end):
            rng=random.Random(initial['chain_seeds'][b]);seq=[]
            for _ in range(3):
                order=list(range(initial['n']));rng.shuffle(order);seq.append(tuple(order))
            genome=(*seq,(0,)*initial['n'])
            score,pos,dims=self.evaluate(genome)
            assert score==initial['meta'][b][1]
            assert [list(pos[i]) for i in range(initial['n'])]==initial['pos'][b]
            self.dims=dims
            self.states.append(dict(genome=genome,pos=pos,score=score,best_genome=genome,best_pos=pos,best=score,steps=0,accepted=0,guided=0,best_step=0,rng=rng))
    def evaluate(self,genome):
        order,dims,pos=self.decoder._sequence_triple_state(self.ids,self.cap,genome)
        score=sum(self.profits[i] for i in order if all(pos[i][a]+dims[i][a]<=self.cap[a] for a in range(3)))
        return score,pos,dims
    def advance(self,steps):
        for s in self.states:
            for _ in range(steps):
                temp=self.schedule[min(s['steps'],len(self.schedule)-1)]/1024
                trial,guided=propose(s['genome'],s['pos'],self.dims,self.profits,self.cap,s['rng'],.8)
                score,pos,_=self.evaluate(trial)
                s['steps']+=1;s['guided']+=guided
                if score>=s['score'] or s['rng'].random()<math.exp((score-s['score'])/temp):
                    s.update(genome=trial,pos=pos,score=score);s['accepted']+=1
                    if score>s['best']:s.update(best=score,best_genome=trial,best_pos=pos,best_step=s['steps'])
    def summary(self):
        s=self.states
        return dict(best=max(x['best'] for x in s),sum_best=sum(x['best'] for x in s),count=len(s),steps=sum(x['steps'] for x in s),accepted=sum(x['accepted'] for x in s),cycles=0,errors=0)

def _init(instance,initial,start,end):
    global _SHARD
    _SHARD=_TripleShard(instance,initial,start,end)

def _call(action,value=None):
    if action=='advance':_SHARD.advance(value)
    elif action=='schedule':_SHARD.schedule=value
    elif action=='snapshot':return _SHARD.states
    elif action=='restore':_SHARD.states=value
    return _SHARD.summary()

class TriplePopulation:
    def __init__(self,instance,initial,workers=4):
        width=(initial['chains']+workers-1)//workers
        self.pools=[ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'),initializer=_init,initargs=(instance,initial,i,min(i+width,initial['chains']))) for i in range(0,initial['chains'],width)]
        self._summaries=[p.submit(_call,'summary').result() for p in self.pools]
    def set_schedule(self,temperatures):
        fs=[p.submit(_call,'schedule',temperatures) for p in self.pools]
        for f in fs:f.result()
    def advance(self,steps):
        self._summaries=[f.result() for f in [p.submit(_call,'advance',steps) for p in self.pools]]
    def summary(self):
        rows=self._summaries
        return dict(best=max(r['best'] for r in rows),mean_best=sum(r['sum_best'] for r in rows)/sum(r['count'] for r in rows),**{k:sum(r[k] for r in rows) for k in ('steps','accepted','cycles','errors')})
    def snapshot(self):return [s for f in [p.submit(_call,'snapshot') for p in self.pools] for s in f.result()]
    def close(self):
        for p in self.pools:p.shutdown()

# Fully native implementation, retaining _TripleShard above as the oracle.
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from transfer_population import validate_schedule,summarize

@lru_cache(maxsize=1)
def _native_library():
    source=Path(__file__).with_name('native_triple_population.c')
    digest=hashlib.sha256(source.read_bytes()+platform.platform().encode()).hexdigest()[:20]
    dest=Path(tempfile.gettempdir())/('3dkp-triple-'+digest+('.dylib' if platform.system()=='Darwin' else '.so'))
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix='3dkp-triple-build-') as folder:
            staged=Path(folder)/dest.name
            subprocess.run([shutil.which('cc') or 'cc','-O3','-std=c99','-shared','-fPIC','-ffp-contract=off',str(source),'-lm','-o',str(staged)],check=True,capture_output=True)
            staged.replace(dest)
    lib=ctypes.CDLL(str(dest));ip=ctypes.POINTER(ctypes.c_int);up=ctypes.POINTER(ctypes.c_uint32)
    lib.nt_run.argtypes=[ctypes.c_int]*3+[ip]*4+[up]*2+[ip]*3+[up,ctypes.c_int]
    lib.nt_run.restype=ctypes.c_int
    return lib

class _NativeTripleShard:
    def __init__(self,initial,start,end):
        self.n=initial['n'];self.batch=end-start;self.lib=_native_library();self.arrays={}
        seq=[];rngs=[]
        for b in range(start,end):
            rng=random.Random(initial['chain_seeds'][b])
            for _ in range(3):
                order=list(range(self.n));rng.shuffle(order);seq.extend(order)
            rngs.extend(rng.getstate()[1])
        positions=[v for chain in initial['pos'][start:end] for row in chain for v in row]
        for key,values in [('seq',seq),('best_seq',seq),('pos',positions),('best_pos',positions)]:self.arrays[key]=(ctypes.c_int*len(values))(*values)
        self.rng=(ctypes.c_uint32*len(rngs))(*rngs)
        meta=[v for row in initial['meta'][start:end] for v in [0,*row[1:]]];self.meta=(ctypes.c_uint32*len(meta))(*meta)
        ds=[v for d in initial['dims'] for v in d];self.dims=(ctypes.c_int*len(ds))(*ds)
        self.profits=(ctypes.c_int*self.n)(*initial['profits']);self.cap=(ctypes.c_int*3)(*initial['cap'])
        self.schedule=(ctypes.c_uint32*1)(1)
    def advance(self,steps):
        if self.lib.nt_run(self.n,self.batch,steps,*[self.arrays[k] for k in ('seq','pos','best_seq','best_pos')],self.meta,self.rng,self.dims,self.profits,self.cap,self.schedule,len(self.schedule)):
            raise RuntimeError('Native triple arguments invalid')
    def snapshot(self):
        rows=[];n=self.n
        for b in range(self.batch):
            rng=random.Random(0);rng.setstate((3,tuple(self.rng[b*625:(b+1)*625]),None))
            meta=list(self.meta[b*10:(b+1)*10]);row=dict(score=meta[1],best=meta[2],steps=meta[3],accepted=meta[4],guided=meta[6],best_step=meta[9],rng=rng)
            for key,name in [('seq','genome'),('best_seq','best_genome')]:row[name]=tuple(tuple(self.arrays[key][(b*3+a)*n:(b*3+a+1)*n]) for a in range(3))+((0,)*n,)
            for key in ('pos','best_pos'):row[key]={i:tuple(self.arrays[key][(b*n+i)*3:(b*n+i+1)*3]) for i in range(n)}
            rows.append(row)
        return rows

class NativeTriplePopulation:
    """Native proposals, MT19937, decoding, Metropolis and archive; four C threads."""
    def __init__(self,instance,initial,workers=4):
        workers=min(workers,initial['chains'])
        if workers<1:raise ValueError('Positive workers required')
        self.pool=ThreadPoolExecutor(max_workers=workers)
        width=(initial['chains']+workers-1)//workers
        self.shards=[_NativeTripleShard(initial,i,min(i+width,initial['chains'])) for i in range(0,initial['chains'],width)]
    def set_schedule(self,temperatures):
        values=validate_schedule(temperatures);schedule=(ctypes.c_uint32*len(values))(*values)
        for shard in self.shards:shard.schedule=schedule
    def advance(self,steps):
        if not isinstance(steps,int) or not 0<=steps<2**31:raise ValueError('Invalid transition count')
        for f in [self.pool.submit(s.advance,steps) for s in self.shards]:f.result()
    def summary(self):return summarize([list(s.meta[b*10:(b+1)*10]) for s in self.shards for b in range(s.batch)])
    def snapshot(self):return [row for s in self.shards for row in s.snapshot()]
    def close(self):self.pool.shutdown()
