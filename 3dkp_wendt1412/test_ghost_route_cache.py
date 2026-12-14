import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from ghost_truck_search import GhostTruckSearch
from truck_zero_search import TruckZeroSearch
from metaheuristics import Placement
from test_vlsi_sa import instance

PATH=Path(__file__).resolve().parent/'experiments/ghost_truck_300s_73_77/source_snapshot/ghost_truck_search.py'
spec=importlib.util.spec_from_file_location('legacy_ghost_for_cache_test',PATH)
legacy=importlib.util.module_from_spec(spec);sys.modules[spec.name]=legacy;spec.loader.exec_module(legacy)

class GhostRouteCacheTests(unittest.TestCase):
    def data(self):
        return instance({i:(1,1,1) for i in range(1,9)},
                        {i:10+i for i in range(1,9)},container=(2,2,1),trucks=2,gamma=1)

    def test_shared_allocation_and_delivery_lookup(self):
        s=GhostTruckSearch(self.data());s.route_cache.clear()
        with patch.object(TruckZeroSearch,'_route',wraps=TruckZeroSearch._route.__get__(s)) as route:
            a=s._route_data([1,3,2]);b=s._route_data([3,2,1])
            self.assertEqual(a,b);self.assertEqual(route.call_count,1)
            self.assertEqual(a[1],s.helper.decoder._route_cost(a[0]))

    def test_duplicate_subset_preserves_pattern_geometry(self):
        s=GhostTruckSearch(self.data());e=s._entry(1,[1])
        s._offer(e,1,[Placement(1,(0,0,0),(1,1,1))])
        before=s.route_cache_stats['misses']
        s._offer(e,1,[Placement(1,(1,0,0),(1,1,1))])
        self.assertEqual(s.route_cache_stats['misses'],before)
        self.assertEqual(s.patterns[s._shape_key(e,1)][0][1],(1,0,0))

    def test_eviction_recomputes_same_result(self):
        s=GhostTruckSearch(self.data(),route_cache_limit=1)
        a=s._route_data([1,2]);s._route_data([3,4]);b=s._route_data([2,1])
        self.assertEqual(a,b);self.assertEqual(len(s.route_cache),1)
        self.assertGreater(s.route_cache_stats['evictions'],0)

    def test_instance_local_routes_and_costs(self):
        d=self.data();a=GhostTruckSearch(d)
        d['costs']={k:2*v for k,v in d['costs'].items()};b=GhostTruckSearch(d)
        self.assertEqual(b._route_data([1,2])[1],2*a._route_data([1,2])[1])

    def test_fixed_step_states_match_frozen_old_solver(self):
        for seed,limit in ((4,0),(5,2),(6,10000)):
            options=dict(seed=seed,inner_time_share=0,cooling=.999)
            old=legacy.GhostTruckSearch(self.data(),**options)
            new=GhostTruckSearch(self.data(),route_cache_limit=limit,**options)
            a=old.advance(30,max_steps=600);b=new.advance(30,max_steps=600)
            self.assertEqual(old.steps,600);self.assertEqual(new.steps,600)
            self.assertEqual(old.rng.getstate(),new.rng.getstate())
            self.assertEqual(a.objective,b.objective)
            self.assertEqual(a.routes,b.routes);self.assertEqual(a.packing,b.packing)
            for v,e in old.current.items():
                f=new.current[v]
                for name in ('pool','lower','upper','packing','tour','delivery_lower','delivery_packing','delivery_tour'):
                    self.assertEqual(getattr(e,name),getattr(f,name),(seed,v,name))

    def test_limit_validation(self):
        for value in (-1,True,1.5):
            with self.assertRaises(ValueError):GhostTruckSearch(self.data(),route_cache_limit=value)

if __name__=='__main__':unittest.main()
