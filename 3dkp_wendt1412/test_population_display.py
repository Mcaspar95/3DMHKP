import queue
import threading
import unittest
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from instance_io import load_instance
from metaheuristics import genetic_algorithm, simulated_annealing, validate_solution
from anchor_sa import anchor_repair_simulated_annealing
from compare_knapsack_heuristics import historical_genetic_algorithm
from historical_hybrid import historical_hybrid_ga
from gui import SolverGUI

ROOT = Path(__file__).resolve().parent

class PopulationDisplayTests(unittest.TestCase):
    def setUp(self):
        self.instance = load_instance(ROOT/'instances/BL9.json')

    def check_solver(self, solver, **kwargs):
        snapshots = []
        result = solver(self.instance, capture_population=True, progress_callback=snapshots.append,
                        population_size=4, seed=2, **kwargs)
        self.assertTrue(snapshots)
        for snap in snapshots:
            self.assertEqual(snap.objective, max(member.objective for member in snap.population_members))
        if result.best_feasible_solution is not None:
            # Feasible-only Anchor has no separate penalized archive.
            archive = result.best_penalized_solution or result.best_feasible_solution
            self.assertGreaterEqual(archive.objective, max(snap.objective for snap in snapshots))
            self.assertEqual(result.objective, result.best_feasible_solution.objective)
            validate_solution(self.instance, result)
            for snap in snapshots:
                validate_solution(self.instance, snap.best_feasible_solution)
        else:
            self.assertGreaterEqual(result.objective, max(snap.objective for snap in snapshots))
        for snap in [*snapshots, result]:
            self.assertEqual(len(snap.population_members), 4)
            if snap.is_feasible is not False:
                validate_solution(self.instance, snap)
            for member in snap.population_members:
                self.assertFalse(member.population_members)
                if member.is_feasible is not False:
                    validate_solution(self.instance, member)
        return result

    def test_python_ga(self):
        self.check_solver(genetic_algorithm, generations=2, progress_interval=1)

    def test_sa(self):
        self.check_solver(simulated_annealing, iterations=2, cooperative_interval=1,
                          progress_interval=1, parallel_workers=1)

    def test_mlx_sa(self):
        self.check_solver(simulated_annealing, iterations=2, cooperative_interval=1,
                          progress_interval=1, absolute_backend='mlx', absolute_relaxation_steps=1,
                          mlx_compaction_bias=3)

    def test_anchor(self):
        self.check_solver(anchor_repair_simulated_annealing, iterations=2, cooperative_interval=1,
                          progress_interval=1)

    def test_historical(self):
        self.check_solver(historical_genetic_algorithm, time_limit=.02, progress_interval=1)

    def test_hybrid_local_population(self):
        result = self.check_solver(historical_hybrid_ga, master_iterations=0,
                                   local_search_seconds=.02)
        self.assertTrue(all('Vehicle 1 local GA member' in s.population_label
                            for s in result.population_members))

    def test_hybrid_multiple_vehicle_populations(self):
        import copy
        instance = copy.deepcopy(self.instance)
        instance['m'] = 2
        instance['vehicles'][2] = instance['vehicles'][1]
        result = historical_hybrid_ga(instance, master_iterations=0, population_size=4,
                                      local_search_seconds=.02, seed=2, capture_population=True)
        self.assertEqual(len(result.population_members), 8)
        for member in result.population_members:
            validate_solution(instance, member)
        self.assertTrue(result.population_members[-1].population_label.startswith('Vehicle 2'))

    def test_anchor_live_population_can_fall_below_incumbent(self):
        from unittest.mock import patch
        import anchor_sa
        template = genetic_algorithm(self.instance, population_size=4, generations=0)
        values = [100, 90, 10, 20]
        decoder = SimpleNamespace(decode=lambda state: replace(template, objective=values[state]))
        snapshots = []
        with patch.object(anchor_sa, 'AnchorDecoder', return_value=decoder), \
             patch.object(anchor_sa, '_random_state', side_effect=[0, 1]), \
             patch.object(anchor_sa, '_neighbor', side_effect=lambda state, *_: state + 2):
            result = anchor_sa.anchor_repair_simulated_annealing(
                self.instance, population_size=2, iterations=1, cooperative_interval=1,
                cotrans_probability=0, initial_temperature=1e30, seed=1,
                progress_interval=1, capture_population=True, progress_callback=snapshots.append)
        self.assertEqual(snapshots[-1].objective, 20)
        self.assertEqual(result.objective, 100)

    def test_capture_does_not_change_python_search(self):
        for solver, kwargs in [(genetic_algorithm,dict(generations=2)),
                               (simulated_annealing,dict(iterations=2,parallel_workers=1)),
                               (anchor_repair_simulated_annealing,dict(iterations=2))]:
            plain=solver(self.instance,population_size=4,seed=8,**kwargs)
            captured=solver(self.instance,population_size=4,seed=8,capture_population=True,**kwargs)
            self.assertFalse(plain.population_members)
            self.assertEqual(plain.objective,captured.objective)
            self.assertEqual(plain.packing,captured.packing)

    def fake_gui(self):
        g=SimpleNamespace(population_frames=deque(),population_ack=None,display_done=False,
                          stop_event=threading.Event(),events=queue.Queue(),drawn=[],finished=False)
        g._draw_solution=lambda s,h:g.drawn.append((s,h))
        g._record_progress=lambda s:None
        g.after=lambda *args:None
        g._finish_display=lambda:setattr(g,'finished',True)
        g._display_population_frame=lambda:SolverGUI._display_population_frame(g)
        g._poll_events=lambda:SolverGUI._poll_events(g)
        return g

    def test_playback_all_members_then_best_and_ack(self):
        best=genetic_algorithm(self.instance,population_size=4,generations=0,seed=1,capture_population=True)
        g=self.fake_gui();ack=threading.Event();g.events.put(('solution',(best,ack)))
        for i in range(4):
            g._poll_events();self.assertFalse(ack.is_set())
        g._poll_events();self.assertTrue(ack.is_set())
        self.assertEqual(len(g.drawn),5)
        self.assertEqual([s.packing for s,h in g.drawn[:-1]],[s.packing for s in best.population_members])
        self.assertEqual(g.drawn[-1][1],'Current population best')
        self.assertEqual(g.drawn[-1][0].objective,best.objective)

    def test_stop_skips_remaining_members_and_finishes(self):
        best=genetic_algorithm(self.instance,population_size=4,generations=0,capture_population=True)
        g=self.fake_gui();g.events.put(('done',best));g._poll_events()
        self.assertFalse(g.finished)
        g.stop_event.set();g._poll_events()
        self.assertTrue(g.finished)
        self.assertEqual(len(g.drawn),2)
        self.assertEqual(g.drawn[-1][1],'Best solution found overall')

    def test_best_only(self):
        best=genetic_algorithm(self.instance,population_size=4,generations=0)
        g=self.fake_gui();ack=threading.Event();g.events.put(('solution',(best,ack)));g._poll_events()
        self.assertEqual(len(g.drawn),1);self.assertTrue(ack.is_set())

if __name__ == '__main__':
    unittest.main()
