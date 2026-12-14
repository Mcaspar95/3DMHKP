import itertools
import math
import random
import unittest
from fractions import Fraction

from allocation_search import AllocationSearch, PackingFrontier
from integrated_search import validate_incumbent
from sandwich_search import SandwichSearch
from test_vlsi_sa import instance


def grid_feasible(data, ids):
    """Independent exhaustive integer-grid oracle, with occupied-cell bit masks."""
    container = data['vehicles'][1]
    options = []
    for i in ids:
        choices = []
        for dims in set(itertools.permutations(data['items'][i])):
            for position in itertools.product(*(range(container[a]-dims[a]+1) for a in range(3))):
                cells = 0
                for offset in itertools.product(*(range(d) for d in dims)):
                    x,y,z = (position[a]+offset[a] for a in range(3))
                    cells |= 1 << (x+container[0]*(y+container[1]*z))
                choices.append(cells)
        options.append(choices)
    def place(index, occupied):
        if index == len(options):
            return True
        return any(not (cells & occupied) and place(index+1, occupied|cells)
                   for cells in options[index])
    return place(0,0)


def exhaustive(data):
    ids = sorted(data['items'])
    best = 0
    for count in range(len(ids)+1):
        for selected in itertools.combinations(ids, count):
            cap = data.get('weight_capacity')
            if cap is not None and sum(data['weights'].get(i,0) for i in selected) > cap:
                continue
            if sum(math.prod(data['items'][i]) for i in selected) > math.prod(data['vehicles'][1]):
                continue
            if not grid_feasible(data, selected):
                continue
            cost = min((sum(data['costs'][a,b] for a,b in zip((0,*tour),(*tour,0)))
                        for tour in itertools.permutations(selected)), default=0) if selected and data['gamma'] else 0
            best = max(best, sum(data['revenues'][i] for i in selected)-cost)
    return best


class AllocationSearchTests(unittest.TestCase):
    def test_every_intermediate_bound_contains_exhaustive_optimum(self):
        for seed in range(20):
            rng = random.Random(seed)
            data = instance({i:(rng.randint(1,3),rng.randint(1,2),1) for i in range(1,5)},
                            {i:rng.randint(-2,15) for i in range(1,5)}, container=(3,2,1),
                            weights={i:rng.randint(0,3) for i in range(1,5)}, capacity=4, gamma=1)
            data['costs'] = {(a,b):rng.randint(0,5) for a in range(5) for b in range(5) if a != b}
            optimum = exhaustive(data)
            search = AllocationSearch(data,1,data['items'])
            previous = search.upper
            for _ in range(10000):
                self.assertLessEqual(search.lower, optimum)
                self.assertGreaterEqual(search.upper, optimum)
                self.assertLessEqual(search.upper, previous)
                previous = search.upper
                if search.complete:
                    break
                search.advance(1, max_steps=1)
            self.assertTrue(search.complete, seed)
            self.assertEqual(search.lower, optimum, seed)
            self.assertEqual(search.upper, optimum, seed)
            session = SandwichSearch(data)
            entry = session.current[1]
            if search.packing:
                session._offer(entry,1,*search.witness())
            validate_incumbent(data,session._fleet({1:entry}))

    def test_geometric_infeasibility_tightens_after_all_cheap_stages(self):
        data = instance({i:(2,2,1) for i in (1,2,3)}, {i:10 for i in (1,2,3)},
                        container=(4,3,1), trucks=2)
        session = SandwichSearch(data)
        entry = session._entry(1,[1,2,3])
        session._visit(entry,1,lambda:False,allow_inner=False)
        for _ in range(17):
            session._tighten(entry,1)
        self.assertEqual(entry.lower,20)
        self.assertGreaterEqual(entry.upper,30)
        session._refine_bounds(entry,1,1,lambda:False)
        self.assertTrue(entry.bound_search.complete)
        self.assertEqual((entry.lower,entry.upper),(20,20))
        self.assertEqual(session.stats['bound_completions'],1)
        self.assertGreater(session.stats['bound_upper_improvements'],0)

    def test_unfinished_geometry_retains_bound_and_continuation(self):
        data = instance({i:(2,2,1) for i in (1,2,3)}, {i:10 for i in (1,2,3)}, container=(4,3,1))
        search = AllocationSearch(data,1,data['items'])
        for _ in range(100):
            search.advance(1,max_steps=1)
            if search.pending and search.pending[-1].kind == 'pack':
                break
        node = search.pending[-1]
        self.assertEqual(node.kind,'pack')
        self.assertEqual(search.upper,30)
        search.advance(1,max_steps=1)
        self.assertIs(search.pending[-1].state,node.state)
        self.assertEqual(search.upper,30)
        search.advance(1,stop_callback=lambda:True)
        self.assertEqual(search.upper,30)
        search.advance(2)
        self.assertTrue(search.complete)
        self.assertEqual(search.upper,20)

    def test_negative_profit_customer_can_reduce_nonmetric_tour_cost(self):
        data = instance({1:(1,1,1),2:(1,1,1)}, {1:10,2:-1}, gamma=1)
        data['costs'] = {(0,1):100,(1,0):0,(0,2):0,(2,0):0,(1,2):0,(2,1):0}
        search=AllocationSearch(data,1,[1,2])
        search.advance(1)
        self.assertTrue(search.complete)
        self.assertEqual(search.lower,9)
        self.assertEqual(set(search.tour[1:-1]),{1,2})

    def test_decimal_dimensions_are_not_rounded_to_integer_grid(self):
        data=instance({i:(.1,1,1) for i in (1,2,3)}, {i:.1 for i in (1,2,3)}, container=(.3,1,1))
        search=AllocationSearch(data,1,data['items'])
        search.advance(1)
        self.assertTrue(search.complete)
        self.assertEqual(search.lower,Fraction(3,10))
        self.assertGreaterEqual(search.upper,search.lower)
        self.assertEqual(len(search.packing),3)

    def test_witness_prunes_frontier_and_bad_witness_cannot_prune(self):
        data=instance({1:(1,1,1)}, {1:10})
        from metaheuristics import Placement
        search=AllocationSearch(data,1,[1])
        self.assertFalse(search.offer([Placement(1,(99,0,0),(1,1,1))],(0,1,0)))
        self.assertEqual(search.lower,0)
        self.assertTrue(search.offer([Placement(1,(0,0,0),(1,1,1))],(0,1,0)))
        self.assertTrue(search.complete)
        self.assertEqual(search.upper,10)

    def test_live_bound_eviction_preserves_cached_bounds_and_restarts_safely(self):
        data=instance({i:(2,2,1) for i in range(1,5)}, {i:10 for i in range(1,5)}, container=(4,3,1),trucks=2)
        session=SandwichSearch(data,active_inner_limit=1)
        a,b=session._entry(1,[1,2,3]),session._entry(2,[2,3,4])
        session._refine_bounds(a,1,1,lambda:False)
        previous=a.lower,a.upper,a.packing
        session._refine_bounds(b,2,1,lambda:False)
        self.assertIsNone(a.bound_search)
        self.assertEqual((a.lower,a.upper,a.packing),previous)
        session._refine_bounds(a,1,1,lambda:False)
        self.assertIsNotNone(a.bound_search)
        self.assertEqual((a.lower,a.upper,a.packing),previous)
        self.assertEqual(session.stats['bound_evictions'],2)

    def test_tour_frontier_closes_subtour_relaxation_gap_without_improving_lower(self):
        from metaheuristics import Placement
        data=instance({i:(1,1,1) for i in range(1,5)}, {i:100 for i in range(1,5)}, container=(4,1,1), gamma=1)
        free={(0,1),(1,0),(2,3),(3,4),(4,2)}
        data['costs']={(a,b):0 if (a,b) in free else 10 for a in range(5) for b in range(5) if a!=b}
        search=AllocationSearch(data,1,data['items'])
        self.assertEqual(search.upper,400)
        search.offer([Placement(i,(i-1,0,0),(1,1,1)) for i in range(1,5)], (0,1,2,3,4,0))
        self.assertEqual(search.lower,380)
        self.assertEqual(search.upper,400)
        search.advance(1)
        self.assertTrue(search.complete)
        self.assertEqual((search.lower,search.upper),(380,380))
        self.assertGreater(search.tour_steps,0)

    def test_geometry_oracle_against_independent_grid_enumeration(self):
        checked=0
        for seed in range(100):
            rng=random.Random(seed)
            items={i:(rng.randint(1,3),rng.randint(1,2),1) for i in range(1,5)}
            data=instance(items,{i:10 for i in items},container=(3,3,2))
            if sum(math.prod(d) for d in items.values())>18:
                continue
            expected=grid_feasible(data,tuple(items))
            job=PackingFrontier(items,(3,3,2),tuple(items))
            for _ in range(100000):
                if not job.pending or job.packing is not None:
                    break
                job.step()
            self.assertTrue(not job.pending or job.packing is not None,seed)
            self.assertEqual(job.packing is not None,expected,seed)
            checked+=1
        self.assertGreater(checked,30)

    def test_scheduler_spends_both_shares_and_cache_eviction_cleans_frontier(self):
        from unittest.mock import patch
        data=instance({i:(2,2,1) for i in range(1,4)},{i:10 for i in range(1,4)},container=(4,3,1),trucks=2)
        session=SandwichSearch(data,inner_time_share=.25,bound_share=.5,cache_limit=2)
        a=session._entry(1,[1,2,3])
        session.current={1:a,2:session._entry(2,[])}
        a.visits=3
        clock=[1.]
        def dual(*args):
            clock[0]+=.05
            session.stats['bound_seconds']+=.05
        def primal(*args):
            clock[0]+=.05
        with patch('sandwich_search.time.monotonic',side_effect=lambda:clock[0]), \
             patch.object(session,'_refine_bounds',side_effect=dual) as bound, \
             patch.object(session,'_refine_inner',side_effect=primal) as inner:
            session._refine_current(0.,10.,lambda:False)
            session._refine_current(0.,10.,lambda:False)
            session._refine_current(0.,10.,lambda:False)
            session._refine_current(0.,10.,lambda:False)
            self.assertTrue(bound.called)
            self.assertTrue(inner.called)
        other=session._entry(1,[1,2])
        session._refine_bounds(other,1,1,lambda:False)
        session._trim_cache()
        self.assertIsNone(other.bound_search)
        self.assertNotIn(id(other),session.active_bounds)

    def test_empty_and_zero_weight_capacity(self):
        data=instance({1:(1,1,1),2:(1,1,1)},{1:20,2:10},weights={1:1,2:0},capacity=0)
        search=AllocationSearch(data,1,[1,2])
        search.advance(1)
        self.assertTrue(search.complete)
        self.assertEqual(search.lower,10)
        self.assertTrue(AllocationSearch(data,1,[]).complete)


if __name__ == '__main__':
    unittest.main()
