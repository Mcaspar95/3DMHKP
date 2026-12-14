"""Inspect actual Adam states and penalties: no extraction, deletion, or repair.

Four paired inclusion update schedules, one seed and 20 initial chains each. Timed runs
use shared GPU workers. Each history row contains all chains, not a changing
best-chain envelope. Thresholded geometry is diagnostic only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

VARIANTS = ('baseline', 'slow', 'alternate10', 'alternate50')
ROOT = Path(__file__).resolve().parent


CONFIGS = {
    'baseline': {'inclusion_lr': .03, 'every': 1, 'delay': 0, 'cap': 1.},
    'slow': {'inclusion_lr': .003, 'every': 1, 'delay': 0, 'cap': .01},
    'alternate10': {'inclusion_lr': .003, 'every': 10, 'delay': 100, 'cap': .01},
    'alternate50': {'inclusion_lr': .003, 'every': 50, 'delay': 100, 'cap': .01},
}


def strength_at(variant, fraction):
    return 10.


def timescale_step(variant):
    """Freeze inclusion and its moments between updates; separate Adam clocks."""
    import mlx.core as mx
    from continuous_3dkp import continuous_loss
    config = CONFIGS[variant]
    gradient = mx.grad(continuous_loss)

    def step(state, first, second, dims, profits, eligible, tau, beta, iteration, overlap_strength=10.):
        g = gradient(state, dims, profits, eligible, tau, beta, overlap_strength)
        inclusion_update = (iteration > config['delay']) & ((iteration-config['delay']) % config['every'] == 0)
        mask = mx.concatenate([mx.ones((3,), dtype=mx.bool_), inclusion_update[None]])
        first = mx.where(mask, .9*first + .1*g, first)
        second = mx.where(mask, .999*second + .001*g*g, second)
        inclusion_age = mx.maximum(mx.floor((iteration-config['delay'])/config['every']), 1.)
        ages = mx.concatenate([mx.broadcast_to(iteration, (3,)), inclusion_age[None]])
        update = (first/(1-.9**ages))/(mx.sqrt(second/(1-.999**ages))+1e-8)
        p = mx.minimum(mx.maximum(state[..., :3]-.01*update[..., :3], 0), mx.maximum(1-dims,0))
        delta = mx.clip(config['inclusion_lr']*update[..., 3], -config['cap'], config['cap'])
        a = mx.where(inclusion_update, mx.clip(state[..., 3]-delta,0,1)*eligible, state[..., 3])
        return mx.concatenate([p,a[...,None]],axis=-1), first, second
    return mx.compile(step)


def components(state, dims, profits, eligible, tau, beta, strength):
    """Per-chain terms in normalized profit units, plus exact overlap geometry."""
    import mlx.core as mx
    p, a = state[..., :3], state[..., 3]*eligible
    forward = p[:, :, None, :] + dims[None, :, None, :] - p[:, None, :, :]
    backward = p[:, None, :, :] + dims[None, None, :, :] - p[:, :, None, :]
    depths = mx.concatenate([forward, backward], axis=-1)
    penetration = -tau*mx.logsumexp(-depths/tau, axis=-1)
    contact = tau*mx.logaddexp(penetration/tau, mx.array(0.))
    pairs = mx.arange(dims.shape[0])[:, None] < mx.arange(dims.shape[0])[None, :]
    scale = mx.minimum(mx.min(dims, axis=-1)[:, None], mx.min(dims, axis=-1)[None, :])
    pair_profit = mx.sqrt(mx.maximum(profits[:, None]*profits[None, :], 0))
    collision = strength*mx.sum(pairs*pair_profit*a[:, :, None]*a[:, None, :]*contact/scale, axis=(1, 2))
    revenue = mx.sum(a*profits, axis=1)
    integral = beta*mx.sum(profits*a*(1-a), axis=1)
    lengths = mx.maximum(mx.minimum(p[:, :, None, :]+dims[None, :, None, :],
                                   p[:, None, :, :]+dims[None, None, :, :])
                         - mx.maximum(p[:, :, None, :], p[:, None, :, :]), 0)
    volume = mx.prod(lengths, axis=-1)*pairs
    selected = a >= .5
    selected_pairs = selected[:, :, None]*selected[:, None, :]
    return {'soft_revenue': revenue, 'overlap_penalty': collision, 'integrality_penalty': integral,
            'net_soft_objective': revenue-collision-integral,
            'weighted_overlap_container_fraction': mx.sum(volume*a[:, :, None]*a[:, None, :], axis=(1, 2)),
            'threshold_overlap_container_fraction': mx.sum(volume*selected_pairs, axis=(1, 2)),
            'threshold_overlap_pairs': mx.sum((volume>0)*selected_pairs, axis=(1, 2)),
            'threshold_box_count': mx.sum(selected, axis=1),
            'near_zero_count': mx.sum(a <= .01, axis=1),
            'fractional_count': mx.sum((a > .01) & (a < .99), axis=1),
            'mean_fractionality': mx.mean(4*a*(1-a), axis=1),
            'threshold_revenue': mx.sum(profits*selected, axis=1)}


def cpu_audit(state, instance, ids):
    """Strict double-precision check of the unmodified thresholded final state."""
    c = instance['vehicles'][1]
    audits = []
    for chain in state:
        boxes = [(i, [float(v)*upper for v, upper in zip(row[:3], c)], instance['items'][i])
                 for i, row in zip(ids, chain) if row[3] >= .5]
        outside = 0; wall = 0.; overlaps = 0; volume = 0.
        for i, p, d in boxes:
            excursion = max([0., *[-x for x in p], *[x+side-upper for x, side, upper in zip(p, d, c)]])
            outside += excursion > 0
            wall = max(wall, excursion)
        for j, (_, p, d) in enumerate(boxes):
            for _, q, e in boxes[j+1:]:
                lengths = [max(0., min(x+dx, y+dy)-max(x, y)) for x, dx, y, dy in zip(p, d, q, e)]
                v = math.prod(lengths)
                overlaps += v > 0
                volume += v
        audits.append({'selected': len(boxes), 'threshold_revenue': sum(instance['revenues'][i] for i, _, _ in boxes),
                       'overlap_pairs': overlaps, 'overlap_volume': volume,
                       'outside_boxes': outside, 'maximum_wall_excursion': wall,
                       'feasible': overlaps == 0 and outside == 0})
    return audits


def worker(args):
    import mlx.core as mx
    from continuous_3dkp import adam_step, check_instance
    from instance_io import load_instance
    instance = load_instance(args.instance, gamma=0)
    check_instance(instance)
    ids = sorted(instance['items']); c = instance['vehicles'][1]
    dims = [instance['items'][i] for i in ids]
    revenues = [instance['revenues'][i] for i in ids]
    # The selected diagnostic instance has no impossible or nonpositive items.
    assert all(r>0 and all(d<=upper for d, upper in zip(ds,c)) for r,ds in zip(revenues,dims))
    rng = random.Random(args.seed)
    positions = [[[rng.random()*(upper-d) for upper,d in zip(c,ds)] for ds in dims] for _ in range(args.population)]
    allocations = [[rng.uniform(.25,.75) for _ in ids] for _ in range(args.population)]
    initial = [[[*(x/upper for x,upper in zip(p,c)),a] for p,a in zip(row,aa)] for row,aa in zip(positions,allocations)]
    initial_hash = hashlib.sha256(json.dumps(initial).encode()).hexdigest()
    d = mx.array([[x/upper for x,upper in zip(ds,c)] for ds in dims])
    profit_scale = max(revenues); profits = mx.array(revenues)/profit_scale
    eligible = mx.ones((len(ids),), dtype=mx.bool_)
    state = mx.array(initial); first = mx.zeros_like(state); second = mx.zeros_like(state)
    # Compile both kernels before the timed run, then restore identical states.
    step = timescale_step(args.worker); measure = mx.compile(components)
    warm = step(state,first,second,d,profits,eligible,mx.array(.03),mx.array(0.),mx.array(1.),mx.array(10.))
    mx.eval(warm, measure(state,d,profits,eligible,mx.array(.03),mx.array(0.),mx.array(10.)))
    history = []; steps = 0; start = time.perf_counter()
    last_sample = -1.; sample_parameters = (.03, 0., strength_at(args.worker,0.))

    def record(elapsed):
        tau,beta,strength = sample_parameters
        terms = measure(state,d,profits,eligible,mx.array(tau),mx.array(beta),mx.array(strength))
        mx.eval(terms)
        values = {k:v.tolist() for k,v in terms.items()}
        for key in ('soft_revenue','overlap_penalty','integrality_penalty','net_soft_objective','threshold_revenue'):
            values[key] = [v*profit_scale for v in values[key]]
        history.append({'seconds':elapsed,'steps':steps,'tau':tau,'beta':beta,'overlap_strength':strength,**values})

    record(0.)
    while time.perf_counter()-start < args.seconds:
        elapsed = time.perf_counter()-start
        fraction = min(1.,elapsed/args.seconds)
        sample_parameters = (.03*(.0001/.03)**fraction,.5*fraction**2,strength_at(args.worker,fraction))
        tau,beta,strength = [mx.array(v) for v in sample_parameters]
        for _ in range(10):
            steps += 1
            state,first,second = step(state,first,second,d,profits,eligible,tau,beta,mx.array(float(steps)),strength)
        mx.eval(state,first,second)
        elapsed = time.perf_counter()-start
        if elapsed-last_sample >= .25:
            record(elapsed); last_sample=elapsed
    elapsed=time.perf_counter()-start
    record(elapsed)
    final = state.tolist()
    result = {'variant':args.worker,'seconds_budget':args.seconds,'actual_seconds':elapsed,'seed':args.seed,
              'population':args.population,'steps':steps,'initial_state_sha256':initial_hash,
              'initial_state':initial,'final_state':final,'ids':ids,'history':history,
              'final_cpu_audit':cpu_audit(final,instance,ids),
              'input_sha256':hashlib.sha256(args.instance.read_bytes()).hexdigest(),
              'update_config':CONFIGS[args.worker], 'repair':False,'selection_threshold_diagnostic_only':.5}
    (args.output/f'{args.worker}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(args.worker,'complete',steps,'steps',round(elapsed,2),'seconds',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',type=Path,default=ROOT/'instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json')
    parser.add_argument('--seconds',type=float,default=300)
    parser.add_argument('--population',type=int,default=20)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/adam_timescales_UR90_300s')
    parser.add_argument('--worker',choices=VARIANTS)
    args=parser.parse_args()
    if args.worker:
        worker(args); return
    args.output.mkdir(parents=True,exist_ok=True)
    if any((args.output/f'{v}.json').exists() for v in VARIANTS):
        raise RuntimeError('Refusing to overwrite previous results')
    snapshot=args.output/'source_snapshot'; snapshot.mkdir(exist_ok=True)
    hashes={}
    for name in ['adam_timescale_diagnostic.py','continuous_3dkp.py','instance_io.py']:
        data=(ROOT/name).read_bytes(); (snapshot/name).write_bytes(data)
        hashes[name]=hashlib.sha256(data).hexdigest()
    manifest={'configs':CONFIGS,'variants':VARIANTS,'seed':args.seed,'population':args.population,'seconds':args.seconds,
              'started_unix':time.time(),'workers':4,'shared_device':'Metal GPU','source_sha256':hashes,
              'instance':str(args.instance),'repair':False}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def launch(variant):
        with (args.output/f'{variant}.log').open('w') as log:
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',variant,
                     '--instance',str(args.instance),'--seconds',str(args.seconds),'--seed',str(args.seed),
                     '--population',str(args.population),'--output',str(args.output)]
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Worker {variant} failed: see {variant}.log')
        print(variant,'complete',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(launch,VARIANTS))
    print('All raw-Adam diagnostics complete',flush=True)


if __name__=='__main__':
    main()
