"""Native CPU reference for targeted multi-edge XYZ reinsertion."""
import ctypes as ct
from functools import lru_cache
import hashlib,platform,subprocess
from pathlib import Path
from rotation_population import STATE,CONSTANTS,summary as rotation_summary,NativeRotationPopulation,RotationShard
ROOT=Path(__file__).resolve().parent
COUNTERS=('special_trials','special_nonempty','special_accepted','special_improvements','special_edges_proposed','special_edges_accepted','special_errors','special_downhill','special_downhill_accepted','target_draws','no_target','no_blocker','target_axis_reduced','target_became_feasible','accepted_target_feasible')

def special_summary(rows,counters):
    result=dict(**rotation_summary(rows),mean_current=sum(r[1] for r in rows)/len(rows))
    result.update({k:sum(counters[i::len(COUNTERS)]) for i,k in enumerate(COUNTERS)})
    result['pair_trials']=result['steps']-result['rotations']-result['special_trials']
    result['pair_accepted']=result['accepted']-result['rotations_accepted']-result['special_accepted']
    return result



@lru_cache(None)
def native_target_library():
    names=['native_target_population.c','target_core.h','native_rotation_population.c','rotation_core.h','segment_core.h','native_transfer_population.c','transfer_population_core.h']
    digest=hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in names)+platform.platform().encode()).hexdigest()[:20]
    folder=ROOT/'target_build';folder.mkdir(exist_ok=True);so=folder/f'native_{digest}.so'
    if not so.exists():
        run=subprocess.run(['cc','-O3','-std=c99','-shared','-fPIC','-ffp-contract=off',str(ROOT/names[0]),'-o',str(so)],capture_output=True,text=True)
        if run.returncode:raise RuntimeError(run.stderr)
    lib=ct.CDLL(str(so));lib.tg_run.argtypes=[ct.c_int]*5+[ct.c_void_p]*14+[ct.c_int];lib.tg_run.restype=ct.c_int
    lib.tg_debug.argtypes=[ct.c_int]+[ct.c_void_p]*8;lib.tg_debug.restype=ct.c_int
    return lib



class NativeTargetReference(NativeRotationPopulation):
    def __init__(self,initial,percent=10,rotation_percent=20):
        self.n=initial['n'];self.batch=initial['chains'];self.percent=percent;self.rotation_percent=rotation_percent
        self.shards=[RotationShard(initial,0,self.batch,rotation_percent)];self.lib=native_target_library()
        self.counts=(ct.c_uint64*(self.batch*len(COUNTERS)))()
    def advance(self,steps):
        s=self.shards[0]
        code=self.lib.tg_run(self.n,self.batch,steps,self.rotation_percent,self.percent,
            *[s.arrays[k] for k in STATE+CONSTANTS],self.counts,len(s.arrays['temperature']))
        if code:raise RuntimeError('invalid native target arguments')
    def close(self):pass

