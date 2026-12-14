"""Experimental full-allocation routing with revenue from a packed subset.

Bounds concern max packable revenue in A minus the tour through ALL of A.
The feasible delivery archive is separate and removes ghost visits explicitly.
"""
from rotation_policy import rotation_policy
from rotation_policy import shape_key
import math
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace

from integrated_search import AXES, validate_incumbent
from metaheuristics import Placement, Solution
from population_persistent import PopulationPersistentSearch
from routing_bounds import tsp_lower_bound
from sandwich_search import AllocationEntry, fractional_bound
from truck_zero_search import TruckZeroSearch


@dataclass
class GhostEntry(AllocationEntry):
    status: str = 'FEASIBLE'  # Feasible for the surrogate, not a full-load claim.
    packing_profit: float = 0.
    packing_upper: float = 0.
    route_lower: float = 0.
    delivery_lower: float = 0.
    delivery_packing: tuple = ()
    delivery_tour: tuple = (0,)
    full_route_cost: float = 0.


class GhostTruckSearch(TruckZeroSearch):
    def __init__(self, instance, seed=42, warm_start=None, route_cache_limit=10000, allow_rotations=None, **options):
        instance = rotation_policy(instance, allow_rotations)
        if isinstance(route_cache_limit, bool) or not isinstance(route_cache_limit, int) or route_cache_limit < 0:
            raise ValueError('route_cache_limit must be a nonnegative integer')
        # Instance-local: truck geometry and packing positions do not affect a
        # tour through a fixed customer set. Keep the deterministic tour AND
        # its cost, shared by allocation scoring and the delivery archive.
        self.route_cache_limit = route_cache_limit
        self.route_cache = OrderedDict()
        self.route_cache_stats = dict(hits=0, misses=0, evictions=0)
        super().__init__(instance,seed=seed,warm_start=warm_start,**options)
        self.stats.update(ghost_primal_seconds=0.,ghost_route_seconds=0.)

    def _route_data(self, ids):
        key = tuple(sorted(ids))
        if key in self.route_cache:
            self.route_cache_stats['hits'] += 1
            self.route_cache.move_to_end(key)
            return self.route_cache[key]
        self.route_cache_stats['misses'] += 1
        tour = super()._route(key)
        result = tour, self.helper.decoder._route_cost(tour)
        if self.route_cache_limit:
            self.route_cache[key] = result
            if len(self.route_cache) > self.route_cache_limit:
                self.route_cache.popitem(last=False)
                self.route_cache_stats['evictions'] += 1
        return result

    def _route(self, ids):
        return self._route_data(ids)[0]

    def _entry(self, vehicle, pool):
        pool=tuple(sorted(pool));container=tuple(self.instance['vehicles'][vehicle]);key=(container,self.capacity,pool)
        if key in self.cache:
            self.stats['hits']+=1;self.cache.move_to_end(key);return self.cache[key]
        self.stats['misses']+=1
        eligible=tuple(i for i in pool if all(a<=b for a,b in zip(sorted(self.instance['items'][i]),sorted(container)))
                       and (self.capacity is None or self.weights.get(i,0)<=self.capacity))
        profits={i:max(0,self.revenues[i]) for i in eligible}
        upper=min(sum(profits.values()),fractional_bound(profits,self.volumes,math.prod(container)))
        if self.capacity is not None:upper=min(upper,fractional_bound(profits,{i:self.weights.get(i,0) for i in eligible},self.capacity))
        nodes=(0,*pool);c=self.instance['costs']
        lb=max(sum(min(c[a,b] for b in nodes if b!=a) for a in nodes),
               sum(min(c[b,a] for b in nodes if b!=a) for a in nodes)) if pool else 0.
        tour,cost=self._route_data(pool)
        e=GhostEntry(pool,eligible,-cost,upper-lb,tour=tour,
                     order=sorted(eligible,key=lambda i:(-self.revenues[i]/self.volumes[i],i)),
                     packing_upper=upper,route_lower=lb,full_route_cost=cost)
        self.cache[key]=e;return e

    def _offer(self, entry, vehicle, packing, tour=None):
        ids=[p.customer for p in packing]
        if len(ids)!=len(set(ids)) or not set(ids)<=set(entry.eligible):raise ValueError('Invalid packed subset')
        if self.capacity is not None and sum(self.weights.get(i,0) for i in ids)>self.capacity:
            return False
        revenue=sum(self.revenues[i] for i in ids)
        if revenue>entry.packing_upper+1e-7:raise RuntimeError('Packing bound below witness')
        # Ignore the subset tour supplied by the packing-only inner engine.
        # Surrogate route always visits the entire allocation.
        changed=revenue>entry.packing_profit
        if changed:
            entry.packing_profit=revenue;entry.packing=tuple(packing)
            entry.lower=revenue-entry.full_route_cost
            entry.version+=1;self.stats['lower_improvements']+=1
        # A different, lower-revenue subset can still improve delivery profit.
        # Reuse only an evaluation of this exact served set. Never assume that
        # deleting ghost visits decreases rounded/nonmetric travel costs.
        # Even on a hit, preserve the packing-pattern updates below: a repeated
        # customer subset can arrive with a different useful geometry.
        delivered,delivery_cost=self._route_data(ids)
        value=revenue-delivery_cost
        if value>entry.delivery_lower:
            entry.delivery_lower=value;entry.delivery_packing=tuple(packing);entry.delivery_tour=delivered
        key=(tuple(self.instance['vehicles'][vehicle]),tuple(sorted(shape_key(self.instance, i) for i in ids)))
        self.patterns[key]=tuple((shape_key(self.instance, p.customer),p.position,p.dims) for p in packing)
        self.patterns.move_to_end(key)
        while len(self.patterns)>self.cache_limit:self.patterns.popitem(last=False)
        return changed

    def _visit(self, entry, vehicle, stopped, deadline=math.inf, **kwargs):
        entry.visits+=1
        if stopped() or entry.packing_upper-entry.packing_profit<=1e-7:return
        key=self._shape_key(entry,vehicle)
        if key in self.patterns and (self.capacity is None or sum(self.weights.get(i,0) for i in entry.pool)<=self.capacity):
            buckets=defaultdict(list)
            for i in entry.pool:buckets[shape_key(self.instance, i)].append(i)
            boxes=[Placement(buckets[t].pop(),pos,dims) for t,pos,dims in self.patterns[key]]
            self.stats['pattern_hits']+=1;self._offer(entry,vehicle,boxes);return
        order=list(entry.order)
        if entry.refinements%3==1:order.reverse()
        elif entry.refinements%3==2:self.rng.shuffle(order)
        packing=self.helper._pack(vehicle,order,AXES[entry.refinements%len(AXES)])
        self.helper.cache.clear();entry.refinements+=1;self.stats['refinements']+=1
        self._offer(entry,vehicle,packing)
        self._tighten(entry,vehicle)

    def _tighten(self, entry, vehicle):
        if entry.relaxation_stage>=17:return
        volume=math.prod(self.instance['vehicles'][vehicle]);alpha=entry.relaxation_stage/16
        if self.capacity is None or self.capacity==0:sizes={i:self.volumes[i]/volume for i in entry.eligible}
        else:sizes={i:alpha*self.volumes[i]/volume+(1-alpha)*self.weights.get(i,0)/self.capacity for i in entry.eligible}
        upper=fractional_bound({i:self.revenues[i] for i in entry.eligible},sizes,1.)
        entry.packing_upper=min(entry.packing_upper,upper)
        entry.upper=entry.packing_upper-entry.route_lower;entry.relaxation_stage+=1
        if entry.upper<entry.lower-1e-7:raise RuntimeError('Surrogate bound below witness')

    def _inherit(self, entry, previous, vehicle):
        self._offer(entry,vehicle,[p for p in previous.packing if p.customer in entry.eligible])
        if previous.delivery_packing!=previous.packing:
            self._offer(entry,vehicle,[p for p in previous.delivery_packing if p.customer in entry.eligible])

    def _inner(self, entry, vehicle):
        key=id(entry)
        if entry.inner is not None:self.active_inners.move_to_end(key);return entry.inner
        while len(self.active_inners)>=self.active_inner_limit:
            _,old=self.active_inners.popitem(last=False);old.inner=None;self.stats['inner_evictions']+=1
        data=dict(self._local_instance(entry,vehicle));data['gamma']=0
        data['costs']={edge:0 for edge in data['costs']};data.pop('source',None)
        v=next(iter(data['vehicles']));ids=sorted(p.customer for p in entry.packing)
        revenue=sum(self.revenues[i] for i in ids)
        warm=Solution(revenue,revenue,0.,{v:[0,*ids,0] if ids else [0]},
                      {v:list(entry.packing)},ids,tuple(v if i in ids else 0 for i in sorted(data['items'])),
                      tuple(range(len(data['items']))),is_feasible=True)
        validate_incumbent(data,warm)
        if entry.inner_seed is None:entry.inner_seed=self.inner_rng.randrange(2**31)
        seed=entry.inner_seed if not entry.inner_generation else self.inner_rng.randrange(2**31)
        engine=PopulationPersistentSearch(data,seed=seed,warm_start=warm,cooling_horizon=self.inner_cooling_horizon or 30.,**self.inner_options)
        engine.elapsed=entry.inner_seconds;entry.inner_generation+=1;entry.inner=engine
        self.active_inners[key]=entry;self.stats['inner_starts']+=1;return engine

    def _refine_current(self, started, deadline, stopped):
        allowance=self._refinement_allowance(started,deadline)
        if allowance<.005 or stopped():return
        gaps=[(v,e) for v,e in self.current.items() if e.upper-e.lower>1e-7]
        if not gaps:return
        packing=[(v,e) for v,e in gaps if e.packing_upper-e.packing_profit>1e-7]
        routes=[(v,e) for v,e in gaps if e.full_route_cost-e.route_lower>1e-7]
        # Divide earned deep effort equally while both kinds of work exist;
        # otherwise give the available credit to the unresolved component.
        primal=bool(packing) and (not routes or self.stats['ghost_primal_seconds']<=self.stats['ghost_route_seconds'])
        candidates=packing if primal else routes
        if not candidates:return
        v,e=max(candidates,key=lambda p:(p[1].upper-p[1].lower)/(.05+p[1].inner_seconds+p[1].bound_seconds))
        begin=time.monotonic()
        try:
            if primal:self._refine_inner(e,v,allowance,stopped)
            else:
                lb=tsp_lower_bound(self.instance['costs'],[0,*e.pool],deadline=min(deadline,begin+min(.01,allowance)),stop_callback=stopped)
                e.route_lower=max(e.route_lower,lb);e.upper=e.packing_upper-e.route_lower
                if e.upper<e.lower-1e-7:raise RuntimeError('Route bound below witness')
        finally:
            spent=time.monotonic()-begin;self.inner_wall_seconds+=spent
            self.stats['ghost_primal_seconds' if primal else 'ghost_route_seconds']+=spent
            if not primal:e.bound_seconds+=spent;self.stats['bound_seconds']+=spent

    def _record(self, entries, started, callback):
        if sum(e.delivery_lower for e in entries.values())<=self.best.objective+1e-9:return
        packing={v:list(e.delivery_packing) for v,e in entries.items()}
        routes={v:list(e.delivery_tour) for v,e in entries.items()}
        served=sorted(p.customer for ps in packing.values() for p in ps)
        revenue=sum(self.revenues[i] for i in served)
        cost=sum(self.helper.decoder._route_cost(r) for r in routes.values())
        assignment={i:v for v,r in routes.items() for i in r[1:-1]}
        solution=Solution(revenue-cost,revenue,cost,routes,packing,served,
                          tuple(assignment.get(i,0) for i in sorted(self.instance['items'])),
                          tuple(range(len(self.instance['items']))),is_feasible=True)
        validate_incumbent(self.instance,solution)
        self.best=solution
        self.history.append(dict(seconds=self.elapsed+time.monotonic()-started,objective=solution.objective))
        if callback:
            from dataclasses import replace
            callback(replace(solution,search_steps=self.steps,elapsed_seconds=self.history[-1]['seconds']))

    def _proposal(self):
        # Count the previous accepted state, without altering its RNG or moves.
        ghosts=sum(len(e.pool)-len(e.packing) for e in self.current.values())
        self.stats['ghost_state_samples']=self.stats.get('ghost_state_samples',0)+1
        self.stats['ghost_state_boxes']=self.stats.get('ghost_state_boxes',0)+ghosts
        self.stats['ghost_state_nonempty']=self.stats.get('ghost_state_nonempty',0)+int(ghosts>0)
        return super()._proposal()


def ghost_sandwich_search(instance, time_limit=300, seed=42, warm_start=None,
                          progress_callback=None, stop_callback=None, allow_rotations=None, **kwargs):
    """Run the ghost master and return its feasible delivery incumbent."""
    instance = rotation_policy(instance, allow_rotations)
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be finite and positive')
    started = time.monotonic()
    session = GhostTruckSearch(instance, seed=seed, warm_start=warm_start, **kwargs)
    remaining = time_limit - (time.monotonic() - started)
    result = session.best if remaining <= 0 else session.advance(
        remaining, progress_callback=progress_callback, stop_callback=stop_callback)
    return replace(result, elapsed_seconds=time.monotonic() - started)
