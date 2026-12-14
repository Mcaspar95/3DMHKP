import json,time
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv
from environment import ROOT,CORES,TSPEnv,save
SCHEDULES={'greedy':(0.,0.),'constant0.1':(.1,.1),'constant0.5':(.5,.5),'constant1':(1.,1.),'constant2':(2.,2.),
 'geom2to0.01':(2.,.01),'geom5to0.01':(5.,.01),'geom10to0.01':(10.,.01),'geom20to0.01':(20.,.01)}
if __name__=='__main__':
    v=SubprocVecEnv([lambda c=c:TSPEnv(c) for c in CORES],start_method='spawn');rows={}
    opt=json.loads((ROOT/'optimum.json').read_text())['length']
    try:
        for name,schedule in SCHEDULES.items():
            vals=[]
            for block in range(2):
                for lane in range(8):
                    seed=61001+8*block+lane;v.env_method('configure',str(ROOT/'pilot'/name/f'seed{seed}'),seed,schedule,indices=lane)
                v.reset()
                for _ in range(20):_,_,done,info=v.step(np.zeros((8,1),np.float32))
                assert done.all();vals.extend(i['length'] for i in info)
            rows[name]=dict(schedule=schedule,lengths=vals,mean=float(np.mean(vals)),hits=sum(abs(x-opt)<1e-6 for x in vals))
            save(ROOT/'pilot.json',rows);print(name,rows[name]['mean'],rows[name]['hits'],flush=True)
        geometries={k:v for k,v in rows.items() if k.startswith('geom')}
        name=min(geometries,key=lambda k:geometries[k]['mean'])
        save(ROOT/'prior.json',dict(name=name,schedule=rows[name]['schedule'],selection_seeds=list(range(61001,61017))))
    finally:v.close()
