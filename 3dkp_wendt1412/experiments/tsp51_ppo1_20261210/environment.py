import ctypes,json,math,os
from pathlib import Path
import gymnasium as gym
import numpy as np
ROOT=Path(__file__).resolve().parent
CORES=[2,3,4,5,6,7,8,10]
TARGET=428.871756 # Reporting reference only; never used by the policy or SA.
def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)
def coordinates():
    text=(ROOT/'eil51.tsp').read_text().split('NODE_COORD_SECTION')[1].split('EOF')[0]
    xy=np.array([[float(v) for v in line.split()[1:]] for line in text.splitlines() if line.strip()],np.float64)
    assert xy.shape==(51,2);return xy
class Kernel:
    def __init__(self,seed):
        self.lib=ctypes.CDLL(str(ROOT/'kernel.so'))
        self.lib.create.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.c_uint64];self.lib.create.restype=ctypes.c_void_p
        self.lib.advance.argtypes=[ctypes.c_void_p,ctypes.c_double,ctypes.c_double]
        self.lib.fixed_steps.argtypes=[ctypes.c_void_p,ctypes.c_double,ctypes.c_int]
        self.lib.snapshot.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int)]
        self.lib.destroy.argtypes=[ctypes.c_void_p]
        xy=coordinates();self.ptr=self.lib.create(xy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),seed)
    def state(self):
        v=(ctypes.c_double*8)();p=(ctypes.c_int*51)();q=(ctypes.c_int*51)()
        self.lib.snapshot(self.ptr,v,p,q)
        return dict(zip(['current','best','elapsed','steps','accepted','uphill','best_time','max_drift'],v),tour=list(p),best_tour=list(q))
    def close(self):
        if self.ptr:self.lib.destroy(self.ptr);self.ptr=None
def audit(state):
    xy=coordinates()
    for name,key in [('tour','current'),('best_tour','best')]:
        p=state[name];assert sorted(p)==list(range(51))
        exact=sum(math.dist(xy[a],xy[b]) for a,b in zip(p,p[1:]+p[:1]))
        assert abs(exact-state[key])<1e-6,(exact,state[key])
    assert state['max_drift']<1e-5
class TSPEnv(gym.Env):
    def __init__(self,core=None,budget=1.,arm='prior',prior=(10.,.01)):
        if core is not None:os.sched_setaffinity(0,{core})
        self.budget,self.arm,self.prior=budget,arm,prior;self.horizon=20;self.pending=None;self.kernel=None
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(18,),np.float32)
        self.action_space=gym.spaces.Box(-20.,20.,(1,),np.float32)
    def configure(self,folder,seed,schedule=None):self.close();self.pending=(Path(folder),seed,schedule)
    def features(self,s):
        t=self.tick/self.horizon;prev=self.previous;ds=max(1,s['steps']-prev['steps'])
        x=np.array([t,t*t,1-t,(1-t)**2,math.sin(math.pi*t),math.cos(math.pi*t),float(t==0),-s['current']/1000,-s['best']/1000,
          (s['current']-s['best'])/100,(s['accepted']-prev['accepted'])/ds,(s['uphill']-prev['uphill'])/ds,
          (prev['best']-s['best'])/100,math.log1p(s['steps'])/20,self.last_temp/100,(s['elapsed']-s['best_time'])/self.budget,
          s['steps']/1e8,1],np.float32)
        self.previous=s.copy();return x
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if self.pending is None:return np.zeros(18,np.float32),{'inactive':True}
        self.folder,self.seed,self.schedule=self.pending;self.pending=None
        self.kernel=Kernel(self.seed);self.tick=0;self.last_temp=0;self.s=self.kernel.state();self.previous=self.s.copy()
        self.observations=[];self.transitions=[];self.history=[self.s];x=self.features(self.s);self.observations.append(x.tolist());return x,{}
    def step(self,action):
        assert self.kernel is not None
        t=self.tick/(self.horizon-1)
        if self.schedule is not None:
            a,b=self.schedule;temp=a*(b/a)**t if a>0 else 0.
        else:
            base=math.log(self.prior[0])*(1-t)+math.log(self.prior[1])*t if self.arm=='prior' else 0.
            temp=math.exp(np.clip(base+float(action[0]),math.log(.001),math.log(100.)))
        self.kernel.lib.advance(self.kernel.ptr,temp,self.budget*(self.tick+1)/self.horizon)
        self.tick+=1;self.last_temp=temp;self.s=self.kernel.state();self.history.append(self.s)
        done=self.tick==self.horizon;reward=-self.s['best']/100 if done else 0.
        x=self.features(self.s);self.observations.append(x.tolist());self.transitions.append(dict(temperature=temp,reward=reward))
        info={}
        if done:
            audit(self.s);assert self.budget<=self.s['elapsed']<self.budget+.5
            assert all(a['best']>=b['best']-1e-8 for a,b in zip(self.history,self.history[1:]))
            save(self.folder/'result.json',dict(seed=self.seed,**self.s))
            save(self.folder/'trajectory.json',dict(observations=self.observations,transitions=self.transitions,history=self.history))
            save(self.folder/'audit.json',dict(status='passed'))
            info=dict(length=self.s['best'],episode={'r':reward,'l':20});self.close()
        return x,reward,done,False,info
    def close(self):
        if self.kernel:self.kernel.close();self.kernel=None
