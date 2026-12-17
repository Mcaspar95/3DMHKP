import queue
import threading
import unittest
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from gui import PARAMETERS, SolverGUI
from population_persistent import population_persistent_search
from persistent_search import persistent_search
from integrated_search import validate_incumbent
from persistent_search import PersistentSearch
from ghost_truck_search import ghost_sandwich_search
from test_vlsi_sa import instance


class GUIProgressTests(unittest.TestCase):
    def test_ghost_gui_arguments_and_stopping(self):
        def variable(value):
            return SimpleNamespace(get=lambda: value)
        values = {key: variable(default) for key, _, default, _ in PARAMETERS['Ghost Sandwich']}
        g = SimpleNamespace(algorithm=variable('Ghost Sandwich'), param_vars=values,
            show_population=variable(True), seed=variable('6'), time_limit=variable(''),
            trucks=variable('1'), gamma=variable('0'))
        _, _, kwargs = SolverGUI._read_arguments(g)
        self.assertEqual(kwargs['time_limit'], 300.)
        self.assertEqual(kwargs['route_cache_limit'], 10000)
        self.assertNotIn('capture_population', kwargs)
        self.assertNotIn('bound_focus', kwargs)
        stopped = ghost_sandwich_search(self.data, stop_callback=lambda: True, **kwargs)
        validate_incumbent(self.data, stopped)
        self.assertEqual(stopped.search_steps, 0)
        kwargs['time_limit'] = .05
        snapshots = []
        result = ghost_sandwich_search(self.data, progress_callback=snapshots.append, **kwargs)
        self.assertGreater(result.search_steps, 0)
        for solution in [*snapshots, result]:
            validate_incumbent(self.data, solution)
        for invalid in (0, -1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                ghost_sandwich_search(self.data, time_limit=invalid)

    def test_persistent_controls_reach_solvers(self):
        def variable(value):
            return SimpleNamespace(get=lambda: value)
        data = instance({1: (1, 1, 1)}, {1: 5})
        for algorithm, solver in (("Persistent Search", persistent_search),
                                  ("Cooperative Persistent Search", population_persistent_search)):
            with self.subTest(algorithm=algorithm):
                values = {key: variable(default) for key, _, default, _ in PARAMETERS[algorithm]}
                g = SimpleNamespace(algorithm=variable(algorithm), param_vars=values,
                    show_population=variable(True), seed=variable("6"),
                    time_limit=variable("0.05"), trucks=variable("1"), gamma=variable("0"))
                _, _, defaults = SolverGUI._read_arguments(g)
                self.assertNotIn('cooling_horizon', defaults)
                values['cooling_horizon'] = variable("4500")
                if algorithm == "Cooperative Persistent Search":
                    values.update(population_size=variable("10"),
                                  cooperation_temperature=variable("loss"),
                                  cooperation_min_slice=variable("0.02"))
                _, _, kwargs = SolverGUI._read_arguments(g)
                self.assertEqual(kwargs['cooling_horizon'], 4500.)
                result = solver(data, **kwargs)
                validate_incumbent(data, result)
                if algorithm == "Cooperative Persistent Search":
                    self.assertEqual(result.population_size, 10)
                    self.assertEqual(len(result.population_members), 10)

    def setUp(self):
        self.data = instance({1: (1, 1, 1)}, {1: 5})
        figure = Figure()
        self.gui = g = SimpleNamespace(
            instance=self.data, figure=figure, canvas=FigureCanvasAgg(figure),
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

    def test_large_anchor_plot_batches_every_face(self):
        from metaheuristics import Placement, Solution
        ids = list(range(1, 130))
        self.gui.instance = instance({i: (1, 1, 1) for i in ids}, {i: 1 for i in ids},
                                     container=(129, 1, 2))
        boxes = [Placement(i, (i-1, 0, 0), (1, 1, 1)) for i in ids]
        result = Solution(129, 129, 0, {1: [0, *ids, 0]}, {1: boxes}, ids,
                          (1,)*129, tuple(range(129)), absolute_backend='historical-anchor')
        self.gui._draw_solution(result, 'Anchor')
        route, packing = self.gui.figure.axes
        self.assertEqual(len(route.texts), 0)
        self.assertEqual(len(packing.texts), 0)
        self.assertEqual(len(packing.collections), 1)
        self.assertEqual(len(packing.collections[0].get_facecolors()), 6*len(ids))

    def test_persistent_progress_render_acknowledgement_and_completion(self):
        session = PersistentSearch(self.data)
        self.assertTrue(session.best.is_feasible)
        self.assertIsNone(session.best.constraint_violation)
        snapshots = [session.best]
        result = session.advance(.02, progress_callback=snapshots.append)
        g = self.gui
        # Exercise the failing status path as well as drawing and worker release.
        for snapshot in snapshots:
            g.events.put(('status', snapshot))
        ack = threading.Event()
        g.events.put(('solution', (result, ack)))
        SolverGUI._poll_events(g)
        self.assertTrue(ack.is_set())
        self.assertTrue(g.scheduled)
        g.events.put(('done', result))
        SolverGUI._poll_events(g)
        self.assertTrue(g.finished)
        self.assertTrue(any('; feasible' in m for m in g.messages))

    def test_missing_and_partial_violation_diagnostics(self):
        base = PersistentSearch(self.data).best
        for feasible in (True, False):
            for total, overlap, boundary, capacity in (
                    (None, None, None, None), (1.25, None, None, None),
                    (None, .25, None, 1.), (0., 0., 0., 0.)):
                with self.subTest(feasible=feasible, total=total, overlap=overlap):
                    solution = replace(base, is_feasible=feasible,
                                       constraint_violation=total, overlap_violation=overlap,
                                       boundary_violation=boundary, capacity_violation=capacity)
                    self.gui._draw_solution(solution, 'Current search state')
                    message = self.gui.messages[-1]
                    self.assertIn('; feasible' if feasible else '; INFEASIBLE', message)
                    self.assertEqual('violation ' in message, total is not None)
                    for label, value in [('overlap', overlap), ('boundary', boundary),
                                         ('capacity', capacity)]:
                        self.assertEqual(label + ' ' in message, value is not None)
                    self.assertNotIn('None', message)

    def test_temperature_status_updates_slider_and_manual_queue(self):
        g = self.gui
        settings = {'to': 10}
        values, labels = [], []
        g.temperature_scale = SimpleNamespace(cget=settings.get, configure=lambda **kw: settings.update(kw))
        g.temperature_value = SimpleNamespace(set=values.append)
        g.temperature_label = SimpleNamespace(set=labels.append)
        g.temperature_updates = queue.SimpleQueue()
        g.running = True
        g._record_progress(replace(PersistentSearch(self.data).best, temperature=37.5))
        self.assertEqual(values[-1], 37.5)
        self.assertIn('37.5', labels[-1])
        self.assertGreaterEqual(settings['to'], 37.5)
        self.assertTrue(g.temperature_updates.empty())
        SolverGUI._temperature_changed(g, '20')
        self.assertEqual(g.temperature_updates.get_nowait(), 20)


if __name__ == '__main__':
    unittest.main()
