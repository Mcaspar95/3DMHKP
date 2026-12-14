import copy
import inspect
import random
import unittest
from dataclasses import replace

from metaheuristics import Placement, validate_solution
from vlsi_sa import (AXES, Floorplan, FloorplanDecoder, compact, exchange,
                     neighbor, vlsi_blend_simulated_annealing)


def instance(items, revenues, container=(4, 2, 2), trucks=1, weights=None, capacity=None, gamma=0):
    ids = list(items)
    return dict(n=len(items), m=trucks, gamma=gamma,
                items=items, revenues=revenues, vehicles={v: container for v in range(1, trucks + 1)},
                coords={i: (i, 0) for i in [0] + ids},
                costs={(i, j): gamma * abs(i - j) for i in [0] + ids for j in [0] + ids if i != j},
                weights=weights or {}, weight_capacity=capacity)


class VLSIBlendTests(unittest.TestCase):
    def check(self, data, result):
        validate_solution(data, result)
        self.assertEqual(sorted(result.served), sorted(p.customer for ps in result.packing.values() for p in ps))
        self.assertEqual(len(result.served), len(set(result.served)))
        for ps in result.packing.values():
            for p in ps:
                self.assertEqual(sorted(p.dims), sorted(data['items'][p.customer]))

    def test_group_exchange_replaces_one_box_with_two(self):
        data = instance({1: (4, 2, 2), 2: (2, 2, 2), 3: (2, 2, 2)}, {1: 5, 2: 4, 3: 4})
        decoder = FloorplanDecoder(data)
        state = Floorplan((1, 1, 1), (0, 1, 2), (0, 0, 0), (AXES[0],))
        current = decoder.decode(state)
        self.assertEqual(current.revenue, 5)
        candidates = [decoder.decode(exchange(state, current, decoder, random.Random(seed), 2))
                      for seed in range(20)]
        self.assertTrue(any(s.revenue == 8 and s.served == [2, 3] for s in candidates))
        for result in candidates:
            self.check(data, result)

    def test_compaction_opens_space_without_crossing(self):
        packing = [Placement(1, (2, 0, 0), (2, 2, 2)),
                   Placement(2, (6, 0, 0), (2, 2, 2))]
        result = compact(packing, (0, 1, 2))
        self.assertEqual([p.position for p in result], [(0, 0, 0), (2, 0, 0)])
        self.assertEqual(packing[0].position, (2, 0, 0))
        self.assertEqual(compact(result, (0, 1, 2)), result)

    def test_rotation_required(self):
        data = instance({7: (3, 2, 1)}, {7: 10}, container=(1, 3, 2))
        result = vlsi_blend_simulated_annealing(data, iterations=150, population_size=2, seed=4)
        self.check(data, result)
        self.assertEqual(result.served, [7])

    def test_weight_routes_heterogeneous_trucks_and_all_snapshots(self):
        data = instance({i: (1 + i % 3, 1, 2) for i in range(1, 9)},
                        {i: 10 + i for i in range(1, 9)}, trucks=2,
                        weights={i: 2 for i in range(1, 9)}, capacity=5, gamma=.1)
        data['vehicles'][2] = (2, 3, 2)
        original = copy.deepcopy(data)
        snapshots = []
        result = vlsi_blend_simulated_annealing(data, iterations=50, population_size=3,
                                              seed=3, progress_interval=1,
                                              progress_callback=snapshots.append, capture_population=True)
        for snap in [*snapshots, result]:
            self.check(data, snap)
            for member in snap.population_members:
                self.check(data, member)
        self.assertEqual(data, original)
        self.assertEqual([s.objective for s in snapshots], sorted(s.objective for s in snapshots))

    def test_empty_oversize_and_stop(self):
        for data in [instance({}, {}), instance({1: (9, 9, 9)}, {1: 9})]:
            result = vlsi_blend_simulated_annealing(data, iterations=10, seed=1)
            self.check(data, result)
            self.assertEqual(result.served, [])
        data = instance({1: (1, 1, 1)}, {1: 1})
        result = vlsi_blend_simulated_annealing(data, stop_callback=lambda: True)
        self.assertEqual(result.search_steps, 0)
        result = vlsi_blend_simulated_annealing(data, time_limit=0)
        self.assertEqual(result.search_steps, 0)

    def test_repeatability_and_temperature(self):
        data = instance({i: (2, 2, 2) for i in range(1, 5)}, {i: i for i in range(1, 5)})
        kwargs = dict(iterations=30, seed=9, population_size=2, initial_temperature=0,
                      capture_population=True)
        self.assertEqual(vlsi_blend_simulated_annealing(data, **kwargs),
                         vlsi_blend_simulated_annealing(data, **kwargs))
        with self.assertRaises(ValueError):
            vlsi_blend_simulated_annealing(data, temperature_control=lambda: float('nan'))
        for key, value in [('population_size', 0), ('max_group', 0), ('exchange_probability', 2),
                           ('initial_temperature', -1), ('time_limit', float('inf'))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                vlsi_blend_simulated_annealing(data, **{key: value})

    def test_neighborhood_preserves_state_and_feasibility(self):
        rng = random.Random(123)
        data = instance({i: tuple(rng.randint(1, 4) for _ in range(3)) for i in range(1, 16)},
                        {i: rng.randint(1, 20) for i in range(1, 16)}, container=(6, 5, 4), trucks=2)
        decoder = FloorplanDecoder(data)
        state = Floorplan((1,) * 15, tuple(range(15)), (0,) * 15, (AXES[0], AXES[1]))
        for _ in range(100):
            solution = decoder.decode(state)
            self.check(data, solution)
            state = neighbor(state, solution, decoder, rng, .5, 3)
            self.assertEqual(sorted(state.order), list(range(15)))

    def test_gui_registration_parameters_match(self):
        import gui
        self.assertIn('VLSI Blend SA', gui.SA_TEMPERATURE_METHODS)
        allowed = inspect.signature(vlsi_blend_simulated_annealing).parameters
        self.assertTrue(all(key in allowed for key, *_ in gui.PARAMETERS['VLSI Blend SA']))

    def test_greedy_initialization_combinations(self):
        from unittest.mock import patch
        # Density order is 2,3,1; profit order is 1,3,2.
        data = instance({1: (4, 4, 4), 2: (1, 1, 1), 3: (2, 2, 2)},
                        {1: 9, 2: 4, 3: 8}, container=(10, 10, 10))
        for population in (1, 4):
            for density in (False, True):
                for profit in (False, True):
                    with self.subTest(population=population, density=density, profit=profit):
                        shuffles = []
                        class TrackingRandom(random.Random):
                            def shuffle(self, values):
                                shuffles.append(True)
                                return super().shuffle(values)
                        with patch('vlsi_sa.random.Random', TrackingRandom):
                            result = vlsi_blend_simulated_annealing(
                                data, iterations=0, population_size=population, seed=42,
                                capture_population=True, greedy_density_init=density,
                                greedy_profit_init=profit)
                        expected = ([(1, 2, 0)] if density else []) + ([(0, 2, 1)] if profit else [])
                        expected = expected[:population]
                        self.assertEqual(len(shuffles), population - len(expected))
                        self.assertEqual([s.order for s in result.population_members[:len(expected)]], expected)
                        for member in result.population_members:
                            self.check(data, member)
        kwargs = dict(iterations=10, seed=4, population_size=4, capture_population=True)
        self.assertEqual(vlsi_blend_simulated_annealing(data, **kwargs),
                         vlsi_blend_simulated_annealing(data, greedy_density_init=True,
                                                       greedy_profit_init=True, **kwargs))

    def test_gui_initialization_checkboxes_and_arguments(self):
        from unittest.mock import patch, MagicMock
        from types import SimpleNamespace
        import gui
        class Variable:
            def __init__(self, value=None):
                self.value = value
            def get(self):
                return self.value
            def set(self, value):
                self.value = value
        g = SimpleNamespace(algorithm=Variable('VLSI Blend SA'),
                            params_frame=MagicMock(), param_vars={},
                            temperature_label=Variable(''), temperature_value=Variable(0),
                            _temperature_changed=lambda value: None,
                            show_population=Variable(False), seed=Variable('42'),
                            time_limit=Variable(''), trucks=Variable('1'), gamma=Variable('0'))
        g.params_frame.winfo_children.return_value = []
        with patch.object(gui.tk, 'StringVar', Variable), \
             patch.object(gui.ttk, 'Label'), patch.object(gui.ttk, 'Entry'), \
             patch.object(gui.ttk, 'Scale'), patch.object(gui.ttk, 'Checkbutton') as checkbox:
            gui.SolverGUI._show_parameters(g)
        self.assertEqual(checkbox.call_count, 2)
        for key, call in zip(('greedy_density_init', 'greedy_profit_init'), checkbox.call_args_list):
            self.assertIs(call.kwargs['variable'], g.param_vars[key])
            self.assertEqual(call.kwargs['onvalue'], '1')
            self.assertEqual(call.kwargs['offvalue'], '0')
        for density, profit in [('0', '0'), ('0', '1'), ('1', '0'), ('1', '1')]:
            g.param_vars['greedy_density_init'].set(density)
            g.param_vars['greedy_profit_init'].set(profit)
            _, _, kwargs = gui.SolverGUI._read_arguments(g)
            self.assertEqual(kwargs['greedy_density_init'], int(density))
            self.assertEqual(kwargs['greedy_profit_init'], int(profit))

    def test_gui_renders_and_acknowledges_real_solver_output(self):
        import queue
        import threading
        from collections import deque
        from types import SimpleNamespace
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from gui import SolverGUI

        for capture in (False, True):
            with self.subTest(capture_population=capture):
                data = instance({1: (2, 2, 2), 2: (2, 2, 2)}, {1: 4, 2: 5})
                snapshots = []
                result = vlsi_blend_simulated_annealing(
                    data, iterations=2, population_size=2, seed=1,
                    capture_population=capture, progress_interval=1,
                    progress_callback=snapshots.append)
                figure = Figure()
                g = SimpleNamespace(
                    instance=data, figure=figure, canvas=FigureCanvasAgg(figure),
                    temperature_scale=None, population_frames=deque(), population_ack=None,
                    display_done=False, stop_event=threading.Event(), events=queue.Queue(),
                    messages=[], scheduled=[], finished=False)
                g._append_status = g.messages.append
                g.after = lambda *args: g.scheduled.append(args)
                g._finish_display = lambda: setattr(g, 'finished', True)
                g._record_progress = lambda s: SolverGUI._record_progress(g, s)
                g._draw_solution = lambda s, h: SolverGUI._draw_solution(g, s, h)
                g._display_population_frame = lambda: SolverGUI._display_population_frame(g)
                g._poll_events = lambda: SolverGUI._poll_events(g)
                ack = threading.Event()
                g.events.put(('solution', (snapshots[0], ack)))
                for _ in range(len(snapshots[0].population_members) + 1):
                    g._poll_events()
                self.assertTrue(ack.is_set(), 'worker must be released after rendering')
                g.events.put(('status', snapshots[1]))
                g.events.put(('done', result))
                for _ in range(len(result.population_members) + 1):
                    g._poll_events()
                self.assertTrue(g.finished)
                self.assertTrue(g.scheduled)
                self.assertTrue(all('overlap 0, boundary 0, capacity 0' in m for m in g.messages))


if __name__ == '__main__':
    unittest.main()
