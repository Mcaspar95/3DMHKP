"""Experimental mandatory-load sandwich SA with an explicit unserved truck 0.

Integer-instance pilot. Uses no BKS or reference routes. Accepted states are
feasible; UNKNOWN packing attempts cannot contribute a feasible lower bound.
The inherited optional-load solver and defaults are unchanged.
"""
from rotation_policy import shape_key
import math
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, replace

from exact_benders import _check_instance, packing_oracle
from integrated_search import AXES, validate_incumbent
from metaheuristics import Placement
from routing_bounds import tsp_lower_bound
from sandwich_search import AllocationEntry, SandwichSearch


@dataclass
class FixedEntry(AllocationEntry):
    status: str = 'UNKNOWN'
    oracle_attempts: int = 0


class TruckZeroSearch(SandwichSearch):
    def __init__(self, instance, seed=42, warm_start=None, **options):
        _check_instance(instance)
        if 0 in instance['vehicles'] or 0 in instance['items']:
            raise ValueError('Truck/customer zero is reserved')
        self.patterns = OrderedDict()
        self.infeasible_patterns = OrderedDict()
        super().__init__(instance, seed=seed, warm_start=warm_start, **options)
        self.stats.update(zero_proposals=0, mandatory_infeasible=0,
                          mandatory_unknown=0, mandatory_upper_rejects=0,
                          packing_calls=0, packing_unknown=0, packing_seconds=0.,
                          packing_proven_infeasible=0, pattern_hits=0,
                          pattern_cut_hits=0, mandatory_route_seconds=0.)
        # Preserve the parent's random assignment. Pack each random pool once;
        # explicitly put all customers absent from those witnesses in truck 0.
        old = self.current
        self.current = {}
        for v,e in old.items():
            boxes = (list(self.best.packing[v]) if warm_start is not None else
                     self.helper._pack(v,list(e.order),AXES[0]))
            entry = self._entry(v,[p.customer for p in boxes])
            self._offer(entry,v,boxes)
            self.current[v] = entry
        self.helper.cache.clear()
        self._record(self.current,time.monotonic(),None)
        self.initial_objective = self.best.objective

    @property
    def truck_zero(self):
        return tuple(sorted(set(self.instance['items'])-
                            {i for e in self.current.values() for i in e.pool}))

    def _shape_key(self, entry, vehicle):
        return (tuple(self.instance['vehicles'][vehicle]),
                tuple(sorted(shape_key(self.instance, i) for i in entry.pool)))

    def _entry(self, vehicle, pool):
        pool=tuple(sorted(pool));container=tuple(self.instance['vehicles'][vehicle])
        key=(container,self.capacity,pool)
        if key in self.cache:
            self.stats['hits']+=1;self.cache.move_to_end(key)
            return self.cache[key]
        self.stats['misses']+=1
        revenue=sum(self.revenues[i] for i in pool)
        nodes=(0,*pool);c=self.instance['costs']
        routing=bool(self.instance.get('gamma',1))
        route_lb=(max(sum(min(c[a,b] for b in nodes if b!=a) for a in nodes),
                      sum(min(c[b,a] for b in nodes if b!=a) for a in nodes)) if pool and routing else 0.)
        e=FixedEntry(pool,pool,0. if not pool else -math.inf,revenue-route_lb,
                     order=sorted(pool,key=lambda i:(-self.revenues[i]/self.volumes[i],i)),
                     status='FEASIBLE' if not pool else 'UNKNOWN')
        if (sum(self.volumes[i] for i in pool)>math.prod(container) or
            (self.capacity is not None and sum(self.weights.get(i,0) for i in pool)>self.capacity) or
            any(any(a>b for a,b in zip(sorted(self.instance['items'][i]),sorted(container))) for i in pool)):
            e.status='INFEASIBLE'  # Necessary-condition proof, no rounding.
        self.cache[key]=e
        return e

    def _route(self, ids):
        if not ids:return (0,)
        left=set(ids);route=[0];c=self.instance['costs']
        while left:
            i=min(left,key=lambda j:(c[route[-1],j],j));route.append(i);left.remove(i)
        route.append(0)
        return tuple(self.helper.decoder._two_opt(route))

    def _offer(self, entry, vehicle, packing, tour=None):
        if sorted(p.customer for p in packing)!=list(entry.pool):
            return False  # A subset is NOT a witness for a mandatory load.
        if entry.status=='INFEASIBLE':
            raise RuntimeError('Packing witness contradicts proven infeasibility')
        tour=self._route(entry.pool) if tour is None else tuple(tour)
        if sorted(tour[1:-1])!=list(entry.pool) and entry.pool:
            raise ValueError('Tour must contain the entire mandatory load')
        value=sum(self.revenues[i] for i in entry.pool)-self.helper.decoder._route_cost(tour)
        if value>entry.upper+1e-7:
            raise RuntimeError('Mandatory routing bound below feasible witness')
        improved=value>entry.lower
        if improved or entry.status!='FEASIBLE':
            entry.packing,entry.tour=tuple(packing),tuple(tour)
            entry.lower=value;entry.upper=max(entry.upper,value);entry.version+=1
            self.stats['lower_improvements']+=1
        entry.status='FEASIBLE'
        key=self._shape_key(entry,vehicle)
        self.patterns[key]=tuple((shape_key(self.instance, p.customer),p.position,p.dims) for p in packing)
        self.patterns.move_to_end(key)
        while len(self.patterns)>self.cache_limit:self.patterns.popitem(last=False)
        return improved

    def _visit(self, entry, vehicle, stopped, deadline=math.inf, **kwargs):
        entry.visits+=1
        if stopped() or entry.status!='UNKNOWN':return
        key=self._shape_key(entry,vehicle);counts=Counter(key[1])
        for (container,shapes) in self.infeasible_patterns:
            if container==key[0] and not (Counter(shapes)-counts):
                entry.status='INFEASIBLE';self.stats['pattern_cut_hits']+=1;return
        if key in self.patterns:
            buckets=defaultdict(list)
            for i in entry.pool:buckets[shape_key(self.instance, i)].append(i)
            packing=[Placement(buckets[t].pop(),pos,dims) for t,pos,dims in self.patterns[key]]
            self.stats['pattern_hits']+=1;self._offer(entry,vehicle,packing);return
        order=list(entry.order)
        if entry.refinements%3==1:order.reverse()
        elif entry.refinements%3==2:self.rng.shuffle(order)
        packing=self.helper._pack(vehicle,order,AXES[entry.refinements%len(AXES)])
        self.helper.cache.clear();entry.refinements+=1;self.stats['refinements']+=1
        self._offer(entry,vehicle,packing)

    def _inherit(self, entry, previous, vehicle):
        if entry.status!='UNKNOWN':return
        retained=[p for p in previous.packing if p.customer in entry.pool]
        self._offer(entry,vehicle,retained)

    def _proposal(self):
        pools={v:list(e.pool) for v,e in self.current.items()}
        pools[0]=list(self.truck_zero)
        v=self.rng.choice([v for v,p in pools.items() if p])
        w=self.rng.choice([w for w in pools if w!=v])
        a=self.rng.choice(pools[v]);pools[v].remove(a)
        if pools[w] and self.rng.random()<.5:
            b=self.rng.choice(pools[w]);pools[w].remove(b);pools[v].append(b)
        pools[w].append(a)
        if 0 in (v,w):self.stats['zero_proposals']+=1
        proposal=self.current.copy();affected={v,w}-{0}
        for k in affected:
            proposal[k]=self._entry(k,pools[k]);self._inherit(proposal[k],self.current[k],k)
        return proposal,affected

    def _pack_exact(self, entry, vehicle, seconds, stopped):
        begin=time.monotonic();self.stats['packing_calls']+=1
        try:
            entry.oracle_attempts+=1
            status,boxes=packing_oracle(self.instance,entry.pool,self.instance['vehicles'][vehicle],
                                        time_limit=min(seconds,.01*2**min(entry.oracle_attempts-1,4)),
                                        workers=1,seed=self.seed,stop_callback=stopped)
            if status=='FEASIBLE':self._offer(entry,vehicle,boxes)
            elif status=='INFEASIBLE':
                entry.status=status;self.stats['packing_proven_infeasible']+=1
                self.infeasible_patterns[self._shape_key(entry,vehicle)]=None
                while len(self.infeasible_patterns)>256:self.infeasible_patterns.popitem(last=False)
            else:self.stats['packing_unknown']+=1
        finally:
            spent=time.monotonic()-begin
            self.inner_wall_seconds+=spent;self.stats['packing_seconds']+=spent

    def _refine_current(self, started, deadline, stopped):
        allowance=self._refinement_allowance(started,deadline)
        if allowance<.005 or stopped():return
        candidates=[(v,e) for v,e in self.current.items() if e.upper-e.lower>1e-7]
        if not candidates:return
        v,e=max(candidates,key=lambda p:(p[1].upper-p[1].lower)/(.05+p[1].bound_seconds))
        begin=time.monotonic()
        try:
            nodes=[0,*e.pool]
            lb=tsp_lower_bound(self.instance['costs'],nodes,deadline=min(deadline,begin+min(.01,allowance)),stop_callback=stopped)
            upper=sum(self.revenues[i] for i in e.pool)-lb
            if upper<e.lower-1e-7:raise RuntimeError('Route LB contradicts witness')
            if upper<e.upper:
                e.upper=upper;self.stats['bound_upper_improvements']+=1
        finally:
            spent=time.monotonic()-begin;e.bound_seconds+=spent
            self.stats['bound_seconds']+=spent;self.stats['mandatory_route_seconds']+=spent
            self.inner_wall_seconds+=spent

    def _record(self, entries, started, callback):
        if any(e.status!='FEASIBLE' for e in entries.values()):return
        super()._record(entries,started,callback)

    def advance(self, seconds=300, progress_callback=None, stop_callback=None, max_steps=None):
        if not math.isfinite(seconds) or seconds<=0:raise ValueError('Positive finite seconds required')
        if max_steps is not None and (not isinstance(max_steps,int) or max_steps<0):raise ValueError('Invalid max_steps')
        started=time.monotonic();deadline=started+seconds;completed=0
        stopped=lambda:time.monotonic()>=deadline or bool(stop_callback and stop_callback())
        while not stopped() and self.instance['items'] and (max_steps is None or completed<max_steps):
            self._cool_master(self.elapsed+time.monotonic()-started)
            proposal,affected=self._proposal()
            for v in sorted(affected):self._visit(proposal[v],v,stopped,deadline)
            self._record(proposal,started,progress_callback)
            threshold=self.temperature*math.log(max(self.rng.random(),1e-300))
            if any(e.status=='INFEASIBLE' for e in proposal.values()):
                self.stats['mandatory_infeasible']+=1
            elif sum(e.upper for e in proposal.values())-self.score(self.current)<threshold:
                self.stats['mandatory_upper_rejects']+=1
            else:
                for v in sorted(affected):
                    e=proposal[v]
                    if e.status!='UNKNOWN':continue
                    allowance=self._refinement_allowance(started,deadline)
                    if allowance>=.005 and not stopped():self._pack_exact(e,v,allowance,stopped)
                if any(e.status=='INFEASIBLE' for e in proposal.values()):self.stats['mandatory_infeasible']+=1
                elif any(e.status!='FEASIBLE' for e in proposal.values()):self.stats['mandatory_unknown']+=1
                else:
                    self._record(proposal,started,progress_callback)
                    if not stopped() and sum(c*e.midpoint for c,_,e in self._decision_terms(proposal))>=threshold:
                        self.current=proposal;self.stats['accepted']+=1
            self._record(self.current,started,progress_callback)
            self._trim_cache();self.steps+=1;completed+=1
            self._refine_current(started,deadline,stopped)
        self._record(self.current,started,progress_callback)
        validate_incumbent(self.instance,self.best)
        self.elapsed+=time.monotonic()-started
        return replace(self.best,search_steps=self.steps,elapsed_seconds=self.elapsed,temperature=self.temperature,
                       acceptance_rate=self.stats['accepted']/max(1,self.steps))
