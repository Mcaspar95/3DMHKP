import copy
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from integrated_search import validate_incumbent
from persistent_search import LiveTemperature, PersistentSearch, persistent_search
from metaheuristics import Placement
from test_vlsi_sa import instance


class PersistentSearchTests(unittest.TestCase):
    def test_manual_temperature_rescales_and_continues_cooling(self):
        live = LiveTemperature()
        self.assertEqual(live.value(100), 100)
        self.assertEqual(live.value(80, lambda: 40), 40)
        self.assertEqual(live.value(60, lambda: None), 30)
        self.assertEqual(live.value(60, lambda: 0), 0)
        for invalid in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                live.value(60, lambda: invalid)

    def test_temperature_and_periodic_packing_during_stagnation(self):
        data = instance({1: (1, 1, 1)}, {1: 50000})
        snapshots = []
        controls = iter([40])
        result = persistent_search(data, time_limit=1.15,
            progress_callback=snapshots.append,
            temperature_control=lambda: next(controls, None))
        self.assertEqual(snapshots[0].search_steps, 0)
        self.assertTrue(all(s.temperature is not None for s in snapshots))
        self.assertTrue(any(s.elapsed_seconds >= 1 for s in snapshots))
        self.assertLess(result.temperature, 40)

    def test_local_exchange_replaces_one_with_two_preserving_another(self):
        data = instance({1: (2, 2, 2), 2: (1, 2, 2), 3: (1, 2, 2), 4: (1, 2, 2)},
                        {1: 5, 2: 4, 3: 4, 4: 10}, container=(3, 2, 2))
        session = PersistentSearch(data, seed=1)
        original = session._solution({1: [Placement(1, (0, 0, 0), (2, 2, 2)),
                                          Placement(4, (2, 0, 0), (1, 2, 2))]})
        session.current = session._state(original)
        before = copy.deepcopy(session.current)
        with patch.object(session.rng, 'randint', return_value=1):
            result = session._repair(time.monotonic()+1)
        validate_incumbent(data, result.solution)
        self.assertEqual(result.solution.objective, 18)
        self.assertIn(original.packing[1][1], result.solution.packing[1])
        self.assertEqual(session.current, before)
        self.assertEqual(sorted(i for ids in result.pools.values() for i in ids), [1, 2, 3, 4])

    def test_local_insertion_obeys_weight_rotation_and_deadline(self):
        data = instance({7: (3, 2, 1)}, {7: 10}, container=(1, 3, 2), weights={7: 2}, capacity=1)
        session = PersistentSearch(data)
        self.assertIsNone(session._insert(7, 1, [], time.monotonic()+1))
        data['weight_capacity'] = 2
        box = session._insert(7, 1, [], time.monotonic()+1)
        self.assertEqual(box.dims, (1, 3, 2))
        self.assertIsNone(session._insert(7, 1, [], time.monotonic()-1))

    def test_better_same_partition_replaces_elite(self):
        data = instance({1: (1, 1, 1)}, {1: 5})
        session = PersistentSearch(data)
        good = session._state(session._solution({1: [Placement(1, (0, 0, 0), (1, 1, 1))]}))
        # A dominated record with the same partition must not block the better one.
        dominated = replace(good, solution=replace(good.solution, objective=4))
        session.elite = [dominated]
        session._record(good, time.monotonic(), None)
        self.assertEqual(len(session.elite), 1)
        self.assertIs(session.elite[0], good)
        self.assertIs(session.best_state, good)

    def test_weighted_resume_immutability_and_valid_snapshots(self):
        data = instance({i: (1+i % 3, 1, 2) for i in range(1, 9)},
                        {i: 20+i for i in range(1, 9)}, trucks=2,
                        weights={i: 2 for i in range(1, 9)}, capacity=5, gamma=.1)
        data['vehicles'][2] = (2, 3, 2)
        original = copy.deepcopy(data)
        session = PersistentSearch(data, seed=4)
        snapshots = []
        a = session.advance(.15, progress_callback=snapshots.append)
        b = session.advance(.15, progress_callback=snapshots.append)
        self.assertGreaterEqual(b.objective, a.objective)
        self.assertGreater(b.search_steps, a.search_steps)
        for result in [a, b, *snapshots]: validate_incumbent(data, result)
        self.assertEqual(data, original)
        c = persistent_search(data, time_limit=.05, warm_start=b)
        self.assertGreaterEqual(c.objective, b.objective)
        self.assertTrue(all(s['seconds'] >= 0 for s in session.stats.values()))

    def test_stop_empty_and_invalid_time(self):
        for data in [instance({}, {}), instance({1: (1, 1, 1)}, {1: 5})]:
            result = persistent_search(data, stop_callback=lambda: True)
            validate_incumbent(data, result)
            self.assertEqual(result.search_steps, 0)
        for seconds in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError): persistent_search(instance({}, {}), time_limit=seconds)


if __name__ == '__main__': unittest.main()
