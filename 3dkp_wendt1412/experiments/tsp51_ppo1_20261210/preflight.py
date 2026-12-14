import json,math
import numpy as np
from environment import Kernel,audit,coordinates,save,ROOT,TSPEnv
checks=0
for seed in [11,23,71]:
    k=Kernel(seed)
    for temp in [0.,.01,1.,10.,100.]:
        for _ in range(1000):
            before=k.state();k.lib.fixed_steps(k.ptr,temp,1);after=k.state();audit(after)
            assert after['best']<=before['best']+1e-8
            if temp==0:assert after['current']<=before['current']+1e-8
            checks+=1
    k.close()
env=TSPEnv(budget=.2);env.configure(ROOT/'checks/episode',910001,(10.,.01));env.reset()
for tick in range(20):
    _,r,done,trunc,_=env.step(np.zeros(1))
    assert done==(tick==19) and not trunc
    if tick<19:assert r==0
assert r<0
save(ROOT/'preflight.json',dict(status='passed',independent_tour_recomputations=checks*2,greedy_monotonicity=True,terminal_reward_only=True))
