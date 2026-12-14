"""Predeclared matched-seed schedule sweep; same native kernel and wall budget."""
import concurrent.futures,hashlib,json,math,random,statistics,time
from pathlib import Path
import numpy as np
from environment import ROOT,AnchorEnv,CORES
from controller_utils import save

def configurations():
    configs=[]
    for temp in [1,14,28,40,math.sqrt(.1*31661.15),80,112,224,448]:
        configs.append(dict(name=f'constant_{temp:g}',kind='constant',start=temp,end=temp))
    for start,end in [(224,14),(112,28),(56,7),(448,28)]:
        configs.append(dict(name=f'geometric_{start}_{end}',kind='geometric',start=start,end=end))
    for start,end in [(112,28),(224,14)]:
        configs.append(dict(name=f'linear_{start}_{end}',kind='linear',start=start,end=end))
    configs.append(dict(name='step_224_28_at1s',kind='step',start=224,end=28))
    configs.append(dict(name='previous_fixed_schedule',kind='reference'))
    return configs

def temperatures(c):
    if c['kind']=='reference':return None
    result=[]
    for tick in range(20):
        t=tick/19
        if c['kind']=='geometric':temp=c['start']*(c['end']/c['start'])**t
        elif c['kind']=='linear':temp=c['start']+(c['end']-c['start'])*t
        elif c['kind']=='step':temp=c['start'] if tick<4 else c['end']
        else:temp=c['start']
        result.append(temp)
    return result

def episode(config,seed,core):
    folder=ROOT/'suite'/config['name']/f'seed{seed}'
    env=AnchorEnv(core=core,budget=5,interval=.25)
    env.configure(folder,seed)
    temps=temperatures(config)
    try:
        env.reset()
        for tick in range(20):
            env.constant=None if temps is None else temps[tick]
            _,_,done,_,_=env.step([0.])
        assert done
    finally:env.close()
    r=json.loads((folder/'result.json').read_text())
    actions=[json.loads(line) for line in (folder/'actions.jsonl').read_text().splitlines()]
    if temps is not None:
        assert all(math.isclose(a['temperature'],t,rel_tol=1e-12) for a,t in zip(actions,temps))
    return r['revenue']

def main():
    suite=ROOT/'suite';suite.mkdir()
    configs=configurations();seeds=list(range(74001,74065))
    for c in configs:
        ts=temperatures(c)
        if ts is not None:
            assert ts[0]==c['start'] and math.isclose(ts[-1],c['end'])
            assert all(a>=b for a,b in zip(ts,ts[1:]))
    started=time.time()
    manifest=dict(started_unix=started,configs=configs,seeds=seeds,cores=CORES,budget_seconds=5,
        interval_seconds=.25,decisions=20,instance='60-U-R-90',rotations=True,
        schedule_definition='20 piecewise-constant temperatures: first at0s, last at4.75s; step changes at1s',
        selection='Independent validation on64freshseeds; T56.268 is the preselected control; new winner rankings remain exploratory',
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*ROOT.glob('*.py'),*ROOT.glob('src/*')]})
    save(suite/'manifest.json',manifest)
    results={c['name']:[] for c in configs}
    for block in range(8):
        order=list(configs);random.Random(9200+block).shuffle(order)
        for config in order:
            save(suite/'status.json',dict(status='running',block=block,schedule=config['name'],started_unix=started))
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                futures=[pool.submit(episode,config,s,c) for s,c in zip(seeds[8*block:8*(block+1)],CORES)]
                results[config['name']].extend(f.result() for f in futures)
            save(suite/'profits.json',results)
            print(json.dumps(dict(block=block,config=config['name'],mean=statistics.mean(results[config['name']]))),flush=True)
    control='constant_56.2682';rows=[]
    for c in configs:
        p=results[c['name']];d=np.array(p)-np.array(results[control])
        rng=np.random.default_rng(20261209)
        ci=np.percentile(rng.choice(d,(20000,len(seeds))).mean(axis=1),[2.5,97.5])
        rows.append(dict(**c,mean=statistics.mean(p),median=statistics.median(p),best=max(p),worst=min(p),sd=statistics.stdev(p),
            mean_delta_vs56=float(d.mean()),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
            exploratory_paired_ci95=ci.tolist()))
    rows.sort(key=lambda r:r['mean'],reverse=True)
    save(suite/'summary.json',rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,7))
    names=[r['name'].replace('_',' ') for r in rows]
    ax.barh(names,[r['mean'] for r in rows],color=['#367bb5' if r['kind']=='constant' else '#df8f3f' for r in rows])
    ax.invert_yaxis();ax.set_xlim(min(r['mean'] for r in rows)-1500,max(r['mean'] for r in rows)+1000)
    ax.axvline(statistics.mean(results[control]),color='black',linestyle='--',linewidth=1,label='T=56.268 control')
    ax.set_xlabel('Mean best packing profit at 5 seconds (64 fresh paired seeds)');ax.set_title('Constant temperatures and simple cooling schedules')
    ax.legend();ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(suite/'ranking.png',dpi=180)
    save(suite/'status.json',dict(status='complete',runs=1088,started_unix=started,finished_unix=time.time()))
    print(json.dumps(rows,indent=2),flush=True)

if __name__=='__main__':main()
