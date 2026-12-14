"""Exact finite-horizon single-truck admission DP, uniform IID types with replacement.

Acceptance is irrevocable. Repacking and final route optimization are allowed.
Integral rewards and costs permit exact integer-scaled Bellman arithmetic.
Packing UNKNOWN aborts the calculation rather than excluding an action.
"""
from functools import lru_cache
from collections import Counter
from fractions import Fraction
import argparse
import json
import math
import sqlite3
import hashlib
from pathlib import Path
import time

from exact_benders import packing_oracle, _check_instance
from instance_io import load_instance


class UnresolvedPacking(RuntimeError):
    pass


class PackingCache:
    """Persistent certificates for the same orthogonal packing model.

    UNKNOWN is never stored. Transactions commit every 100 checks and at each
    horizon. A crash may lose recent certificates but cannot invent a result.
    """
    def __init__(self, path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS certificates (signature TEXT PRIMARY KEY, feasible INTEGER NOT NULL CHECK(feasible IN (0,1)))')
        self.memory={key:bool(value) for key,value in self.db.execute('SELECT signature,feasible FROM certificates')}
        self.pending=0
    def key(self, signature):
        return json.dumps(['orthogonal-integer-boxes-v1',signature],separators=(',',':'))
    def __contains__(self, signature): return self.key(signature) in self.memory
    def __getitem__(self, signature): return self.memory[self.key(signature)]
    def __setitem__(self, signature, value):
        if type(value) is not bool: raise ValueError('Only certified Boolean results may be cached')
        key=self.key(signature)
        if key in self.memory and self.memory[key]!=value: raise ValueError('Conflicting packing certificate')
        self.memory[key]=value
        self.db.execute('INSERT OR IGNORE INTO certificates VALUES (?,?)',(key,int(value)))
        self.pending+=1
        if self.pending>=100:self.flush()
    def __len__(self):return len(self.memory)
    def flush(self):self.db.commit();self.pending=0
    def close(self):self.flush();self.db.close()


class SingleTruckDP:
    def __init__(self, instance, packing_cache=None, packing_seconds=10, oracle=packing_oracle, progress_callback=None):
        _check_instance(instance)
        if len(instance['vehicles']) != 1:
            raise ValueError('SingleTruckDP requires exactly one truck')
        self.progress_callback = progress_callback
        self.last_progress = time.perf_counter()
        self.current_horizon = None
        self.last_load = None
        self.instance = instance
        self.ids = sorted(instance['items'])
        self.N = len(self.ids)
        if not self.N: raise ValueError('At least one request type is required')
        self.container = tuple(next(iter(instance['vehicles'].values())))
        self.rotations = instance.get('allow_rotations', True)
        self.shapes = [tuple(sorted(instance['items'][i])) if self.rotations else tuple(instance['items'][i]) for i in self.ids]
        self.weights = [instance['weights'].get(i,0) for i in self.ids]
        self.capacity = instance.get('weight_capacity')
        self.revenues = [int(instance['revenues'][i]) for i in self.ids]
        self.volumes = [math.prod(instance['items'][i]) for i in self.ids]
        self.packing_cache = {} if packing_cache is None else packing_cache
        self.packing_seconds = packing_seconds
        self.oracle = oracle
        self.stats = Counter()
        self.start = time.perf_counter()
        self.routes = self._route_costs()
        self.stats['routing_seconds'] = time.perf_counter()-self.start
        self.feasible = lru_cache(None)(self._feasible)
        self.value = lru_cache(None)(self._value)
        self.zero = (0,)*self.N

    def _progress(self, force=False):
        now=time.perf_counter()
        if self.progress_callback and (force or now-self.last_progress>=30):
            self.last_progress=now
            self.progress_callback(dict(horizon=self.current_horizon,elapsed_seconds=now-self.start,
                                        stats=dict(self.stats),shared_physical_cache=len(self.packing_cache),last_load=self.last_load))

    def _route_costs(self):
        """Held-Karp depot tours for every support; valid also for directed costs."""
        n=self.N; costs=self.instance['costs']; paths={}; tours=[0]*(1<<n)
        for mask in range(1,1<<n):
            for j in range(n):
                if not mask & (1<<j): continue
                prev=mask^(1<<j)
                paths[mask,j] = (int(costs[0,self.ids[j]]) if not prev else
                    min(paths[prev,h]+int(costs[self.ids[h],self.ids[j]]) for h in range(n) if prev & (1<<h)))
            tours[mask]=min(paths[mask,j]+int(costs[self.ids[j],0]) for j in range(n) if mask & (1<<j))
        return tours

    def _feasible(self, counts):
        if self.capacity is not None and sum(w*c for w,c in zip(self.weights,counts))>self.capacity:
            self.stats['weight_rejections']+=1; return False
        if sum(v*c for v,c in zip(self.volumes,counts))>math.prod(self.container):
            self.stats['volume_rejections']+=1; return False
        shapes=Counter()
        for shape,c in zip(self.shapes,counts): shapes[shape]+=c
        signature=(self.container,self.rotations,tuple(sorted((s,c) for s,c in shapes.items() if c)))
        if signature in self.packing_cache:
            self.stats['physical_cache_hits']+=1
            return self.packing_cache[signature]
        boxes={};idx=1
        for shape,c in signature[2]:
            for _ in range(c): boxes[idx]=shape;idx+=1
        self.last_load=dict(counts=list(counts),signature=signature)
        self._progress()
        t=time.perf_counter();self.stats['packing_calls']+=1
        verdict,_=self.oracle({'items':boxes,'allow_rotations':self.rotations},list(boxes),self.container,
                              time_limit=self.packing_seconds,workers=1,seed=0)
        self.stats['packing_seconds']+=time.perf_counter()-t
        self.last_load.update(verdict=verdict,seconds=time.perf_counter()-t)
        self._progress()
        if verdict=='UNKNOWN':
            self.stats['packing_unknown']+=1
            raise UnresolvedPacking(f'Packing unresolved for {signature}; no exact value reported for this horizon')
        result=verdict=='FEASIBLE'
        self.stats['packing_feasible' if result else 'packing_infeasible']+=1
        self.packing_cache[signature]=result
        return result

    def _value(self,k,counts):
        # Numerator of V_k(counts), with denominator N**k.
        self.stats['bellman_states']+=1
        if self.stats['bellman_states']%10000==0:self._progress()
        if k==0:
            self.stats['terminal_states']+=1
            mask=sum(1<<j for j,c in enumerate(counts) if c)
            return -self.routes[mask]
        reject=self.value(k-1,counts)
        scale=self.N**(k-1);total=0
        for j in range(self.N):
            self.stats['type_evaluations']+=1
            next_counts=counts[:j]+(counts[j]+1,)+counts[j+1:]
            best=reject
            if self.feasible(next_counts):
                best=max(best,self.revenues[j]*scale+self.value(k-1,next_counts))
            total+=best
        return total

    def decision(self,k,counts,customer):
        """Optimal action after observing a type; ties reject."""
        if k<1 or len(counts)!=self.N or any(c<0 or int(c)!=c for c in counts):
            raise ValueError('Invalid state')
        counts=tuple(counts)
        if not self.feasible(counts): raise ValueError('State is not packable')
        j=self.ids.index(customer);nxt=counts[:j]+(counts[j]+1,)+counts[j+1:]
        if not self.feasible(nxt): return 'reject'
        return 'accept' if self.revenues[j]*self.N**(k-1)+self.value(k-1,nxt)>self.value(k-1,counts) else 'reject'

    def solve(self,k):
        if not isinstance(k,int) or k<0: raise ValueError('Horizon must be a nonnegative integer')
        self.current_horizon=k
        before=time.perf_counter();num=self.value(k,self.zero);elapsed=time.perf_counter()-before
        fraction=Fraction(num,self.N**k)
        return dict(horizon=k,expected_profit=float(fraction),exact_numerator=fraction.numerator,
                    exact_denominator=fraction.denominator,incremental_seconds=elapsed,
                    cumulative_seconds=time.perf_counter()-self.start,
                    value_cache_states=self.value.cache_info().currsize,
                    count_feasibility_cache=self.feasible.cache_info().currsize,
                    shared_physical_cache=len(self.packing_cache),**self.stats)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instances',nargs='+',type=Path)
    parser.add_argument('--horizon',type=int,default=10)
    parser.add_argument('--packing-seconds',type=float,default=10)
    parser.add_argument('--until-packing-timeout',action='store_true',help='Increase horizons until a load is unresolved or all possible loads have been checked')
    parser.add_argument('--packing-cache',type=Path,help='Persistent SQLite cache of certified physical packing results')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('Output exists; choose a new file')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.packing_seconds<=0 or args.horizon<1: parser.error('Positive limits required')
    shared=PackingCache(args.packing_cache) if args.packing_cache else {}
    results=[]
    for path in args.instances:
        ins=load_instance(path)
        # Loader currently omits this optional setting; honor it if provided.
        raw=json.loads(path.read_text());ins['allow_rotations']=raw.get('allow_rotations',True)
        def progress(event):
            args.output.with_suffix('.progress.json').write_text(json.dumps(dict(instance=str(path),**event),indent=2)+'\n')
            print(path.stem,'progress',event['horizon'],f"elapsed={event['elapsed_seconds']:.1f}s",
                  f"calls={event['stats'].get('packing_calls',0)}",f"states={event['stats'].get('bellman_states',0)}",flush=True)
        dp=SingleTruckDP(ins,shared,args.packing_seconds,progress_callback=progress)
        result=dict(instance=str(path.resolve()),customer_ids=dp.ids,customer_types=dp.N,arrivals='uniform IID with replacement',
                    rotations=dp.rotations,packing_workers=1,packing_time_limit=args.packing_seconds,
                    instance_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    cache_entries_at_start=len(shared),horizons=[])
        results.append(result)
        # Every positive-volume feasible multiset has at most this many boxes.
        # At max_boxes+1 all possible candidate loads have been tested. Beyond
        # that point no later horizon can introduce a new packing timeout.
        max_boxes=int(math.prod(dp.container)//min(dp.volumes))
        last_horizon=max_boxes+1 if args.until_packing_timeout else args.horizon
        result['packing_state_exhaustion_horizon']=last_horizon if args.until_packing_timeout else None
        for k in range(1,last_horizon+1):
            try:
                row=dp.solve(k);row['status']='EXACT';result['horizons'].append(row)
                print(path.stem,k,f"profit={row['expected_profit']:.6f}",f"time={row['cumulative_seconds']:.2f}s",
                      f"states={row['value_cache_states']}",f"packing_calls={row.get('packing_calls',0)}",flush=True)
            except UnresolvedPacking as exc:
                result['horizons'].append(dict(horizon=k,status='UNRESOLVED_PACKING',message=str(exc),stats=dict(dp.stats),
                                               cumulative_seconds=time.perf_counter()-dp.start,last_load=dp.last_load))
                result['stop_reason']='PACKING_TIMEOUT'
                print(path.stem,k,str(exc),flush=True);break
            finally:
                if isinstance(shared,PackingCache):shared.flush()
                args.output.write_text(json.dumps(results,indent=2)+'\n')
        else:
            result['stop_reason']='PACKING_STATE_SPACE_EXHAUSTED' if args.until_packing_timeout else 'HORIZON_LIMIT'
            args.output.write_text(json.dumps(results,indent=2)+'\n')
        # Clear recursive bound-method caches explicitly between instances.
        dp.value.cache_clear();dp.feasible.cache_clear()
    if isinstance(shared,PackingCache):shared.close()

if __name__=='__main__':main()
