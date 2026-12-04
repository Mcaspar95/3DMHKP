"""Rotation-enabled native CPU XYZ-transfer population."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import hashlib,platform,subprocess
from itertools import permutations,combinations
from pathlib import Path
from cpu_support import flatten
from transfer_population import initial_population,acceptance_table,validate_schedule,summarize
from direct_graph_sa import decode
ROOT=Path(__file__).resolve().parent
STATE=('adj','pos','best_adj','best_pos','meta','dims','best_dims')
CONSTANTS=('options','counts','profits','cap','acceptance','temperature')

def initial_rotation_population(instance,chains=512,seed=1):
    initial=initial_population(instance,chains,seed)
    base=[list(d) for d in initial['dims']]
    options=[list(dict.fromkeys(permutations(d))) for d in base]
    initial['base_dims']=base
    initial['counts']=[len(row) for row in options]
    initial['options']=[[list(d) for d in row+[row[0]]*(6-len(row))] for row in options]
    initial['dims']=[[list(d) for d in base] for _ in range(chains)]
    initial['best_dims']=[[list(d) for d in base] for _ in range(chains)]
    initial['meta']=[row+[0,0] for row in initial['meta']]
    return initial



def summary(meta):
    return dict(**summarize(meta),rotations=sum(row[10] for row in meta),rotations_accepted=sum(row[11] for row in meta))



@lru_cache(None)
def cpu_library():
    names=['native_rotation_population.c','native_transfer_population.c','transfer_population_core.h','rotation_core.h']
    digest=hashlib.sha256(b''.join((ROOT/name).read_bytes() for name in names)+platform.platform().encode()).hexdigest()[:20]
    folder=ROOT/'rotation_build';folder.mkdir(exist_ok=True)
    so=folder/f'cpu_{digest}.so'
    if not so.exists():
        run=subprocess.run(['cc','-O3','-std=c99','-shared','-fPIC','-ffp-contract=off',str(ROOT/names[0]),'-o',str(so)],capture_output=True,text=True)
        if run.returncode:raise RuntimeError(run.stderr)
    lib=ct.CDLL(str(so));lib.rp_run.argtypes=[ct.c_int]*4+[ct.c_void_p]*13+[ct.c_int];lib.rp_run.restype=ct.c_int
    return lib



class RotationShard:
    def __init__(self,initial,start,end,rotation_percent):
        self.n=initial['n'];self.batch=end-start;self.rotation_percent=rotation_percent
        self.lib=cpu_library();self.arrays={}
        for key in STATE:self.allocate(key,initial[key][start:end],key=='meta')
        for key in ('options','counts','profits','cap'):self.allocate(key,initial[key])
        self.allocate('acceptance',acceptance_table(),True);self.allocate('temperature',[1],True)
    def allocate(self,key,values,unsigned=False):
        values=list(flatten(values));typ=ct.c_uint32 if unsigned else ct.c_int32
        self.arrays[key]=(typ*len(values))(*values)
    def advance(self,steps):
        pointers=[self.arrays[k] for k in STATE+CONSTANTS]
        if self.lib.rp_run(self.n,self.batch,steps,self.rotation_percent,*pointers,len(self.arrays['temperature'])):
            raise RuntimeError('invalid native rotation arguments')



class NativeRotationPopulation:
    def __init__(self,initial,workers=16,rotation_percent=20):
        if not 0<=rotation_percent<=100:raise ValueError('invalid rotation percentage')
        self.n=initial['n'];self.batch=initial['chains'];self.initial=initial
        workers=min(workers,self.batch)
        if workers<1:raise ValueError('positive workers required')
        width=(self.batch+workers-1)//workers
        self.shards=[RotationShard(initial,i,min(i+width,self.batch),rotation_percent) for i in range(0,self.batch,width)]
        self.pool=ThreadPoolExecutor(max_workers=workers)
    def set_schedule(self,temperatures):
        values=validate_schedule(temperatures)
        for s in self.shards:s.allocate('temperature',values,True)
    def advance(self,steps):
        if not isinstance(steps,int) or not 0<=steps<2**31:raise ValueError('invalid steps')
        for f in [self.pool.submit(s.advance,steps) for s in self.shards]:f.result()
    def meta_rows(self):
        return [list(s.arrays['meta'][b*12:(b+1)*12]) for s in self.shards for b in range(s.batch)]
    def summary(self):return summary(self.meta_rows())
    def snapshot(self):
        result={k:[] for k in STATE}
        for s in self.shards:
            for key in STATE:
                v=s.arrays[key]
                if key=='meta':result[key].extend([list(v[b*12:(b+1)*12]) for b in range(s.batch)])
                else:
                    cols=self.n if 'adj' in key else 3
                    result[key].extend([[list(v[(b*self.n+i)*cols:(b*self.n+i+1)*cols]) for i in range(self.n)] for b in range(s.batch)])
        return result
    def winner(self):
        best=max(((s.arrays['meta'][b*12+2],s,b) for s in self.shards for b in range(s.batch)),key=lambda x:x[0])
        score,s,b=best
        return score,[[s.arrays['best_pos'][(b*self.n+i)*3+a] for a in range(3)] for i in range(self.n)],[[s.arrays['best_dims'][(b*self.n+i)*3+a] for a in range(3)] for i in range(self.n)]
    def close(self):self.pool.shutdown()



def packing(initial,winner):
    score,pos,dims=winner;cap=initial['cap']
    boxes=[dict(customer=initial['ids'][i],position=pos[i],dimensions=dims[i],profit=initial['profits'][i]) for i in range(initial['n']) if all(pos[i][a]+dims[i][a]<=cap[a] for a in range(3))]
    assert sum(b['profit'] for b in boxes)==score
    return dict(profit=score,container=cap,packing=boxes)



def audit_rotations(initial,state):
    n=initial['n'];cap=initial['cap'];profits=initial['profits']
    assert len(state['meta'])==initial['chains']
    for b,meta in enumerate(state['meta']):
        assert meta[8]==0 and meta[2]>=meta[1] and meta[2]>=initial['meta'][b][2]
        assert 0<=meta[11]<=meta[10]<=meta[3]
        for gkey,pkey,dkey,scoreidx in [('adj','pos','dims',1),('best_adj','best_pos','best_dims',2)]:
            graph=state[gkey][b];pos=state[pkey][b];dims=state[dkey][b]
            for i in range(n):assert sorted(dims[i])==sorted(initial['base_dims'][i])
            edges=[]
            for i in range(n):assert graph[i][i]==0
            for i,j in combinations(range(n),2):
                assert bool(graph[i][j])!=bool(graph[j][i])
                u,v=(i,j) if graph[i][j] else (j,i);a=graph[u][v]-1
                assert a in (0,1,2);edges.append((u,v,a))
            assert decode(n,dict(enumerate(dims)),edges)==pos,(b,gkey,'coordinates')
            assert all(v>=0 for row in pos for v in row)
            selected=[i for i in range(n) if all(pos[i][a]+dims[i][a]<=cap[a] for a in range(3))]
            assert sum(profits[i] for i in selected)==meta[scoreidx]
            for i,j in combinations(selected,2):
                assert any(pos[i][a]+dims[i][a]<=pos[j][a] or pos[j][a]+dims[j][a]<=pos[i][a] for a in range(3))

