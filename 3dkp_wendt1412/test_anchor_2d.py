"""Planar AnchorSA inputs, proposal parity, GUI views and saved results."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from anchor_sa import AnchorDecoder, anchor_repair_simulated_annealing as solve
from bks_io import load_bks, save_bks
from gui import SolverGUI
from instance_io import is_planar, load_instance
from metaheuristics import validate_solution
from test_anchor_timed import arguments

SAMPLE = Path(__file__).parent / 'instances/rectangles-12.json'


class PlanarAnchorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.data = load_instance(SAMPLE)

    def load(self, **overrides):
        path = self.work/'input.json'
        path.write_text(json.dumps({**json.loads(SAMPLE.read_text()), **overrides}))
        return load_instance(path)

    def test_input_and_rotation_policy(self):
        self.assertTrue(is_planar(self.data))
        self.assertEqual(self.data['vehicles'], {1: (24, 16, 1)})
        self.assertEqual(self.data['gamma'], 0)
        self.assertEqual(AnchorDecoder(self.data).choices[10], ((1, 12, 1), (12, 1, 1)))
        self.assertEqual(AnchorDecoder(self.data).choices[3], ((6, 6, 1),))
        self.assertEqual(AnchorDecoder(self.data, allow_rotations=False).choices[10], ((1, 12, 1),))
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            self.load(container=[24, 16, 1])
        with self.assertRaisesRegex(ValueError, 'coords'):
            self.load(gamma=1)
        legacy = self.load(container=[24, 16, 1], items=self.data['items'])
        self.assertTrue(is_planar(legacy))
        deep = {**legacy, 'items': {**legacy['items'], 1: (1, 7, 12)}}
        self.assertFalse(is_planar(deep))
        self.assertEqual(AnchorDecoder(deep).axes, 3)

    def test_native_and_reference_match_at_every_checkpoint(self):
        def run(reference, rotate):
            snapshots = []
            with patch.dict(os.environ, {'PACKING_PYTHON_REFERENCE': str(reference)}):
                sol = solve(self.data, seed=2**44+1, iterations=400, population_size=1,
                            cotrans_probability=0, allow_rotations=rotate, progress_interval=20,
                            progress_callback=snapshots.append, capture_population=True)
            return sol, snapshots

        for rotate in (False, True):
            with self.subTest(rotate=rotate):
                actual = run(0, rotate)
                self.assertEqual(actual, run(1, rotate))
                for p in actual[0].packing[1]:
                    self.assertEqual((p.position[2], p.dims[2]), (0, 1))
                    if not rotate:
                        self.assertEqual(p.dims, self.data['items'][p.customer])

    @staticmethod
    def draw(instance, result):
        figure = Figure()
        ui = SimpleNamespace(figure=figure, canvas=FigureCanvasAgg(figure), instance=instance,
                             _record_progress=lambda s: None)
        SolverGUI._draw_solution(ui, result)
        return figure.axes

    def test_timed_schedules_and_saved_geometry(self):
        for label in ('Adaptive reheating', 'Relaxation'):
            opts = arguments(label)
            opts['time_limit'] = .08
            result = solve(self.data, **opts)
            self.assertIn(result.sa_dispatch, ('neon', 'avx512bw', 'avx2', 'scalar'))
            self.assertGreater(result.search_steps, 0)
            validate_solution(self.data, result)
            path = self.work/'saved.bks.json'
            save_bks(path, self.data, result)
            data, restored = load_bks(path)
            self.assertEqual(restored.packing, result.packing)
            ax, = self.draw(data, restored)
            self.assertEqual(ax.name, 'rectilinear')
            self.assertEqual(ax.get_aspect(), 1)
            self.assertEqual(len(ax.collections[0].get_paths()), len(restored.served))
            self.assertEqual(ax.get_xlim(), (0, 24))
            self.assertEqual(ax.get_ylim(), (0, 16))

    def test_manual_routing_keeps_map_and_uses_in_plane_rotations(self):
        data = self.load(containers={1: [10, 10], 2: [10, 8]},
                         coords={i: [i, 0] for i in range(13)}, gamma=.1)
        result = solve(data, iterations=75, population_size=2, seed=2, constructive_seed=True)
        validate_solution(data, result)
        axes = self.draw(data, result)
        self.assertEqual(len(axes), 1+sum(bool(v) for v in result.packing.values()))
        self.assertTrue(all(ax.name == 'rectilinear' for ax in axes))
        for boxes in result.packing.values():
            self.assertTrue(all(p.dims[2] == 1 and p.position[2] == 0 for p in boxes))

    def test_dense_view(self):
        n = 1024
        data = dict(n=n, m=1, gamma=0, items={i: (1, 1, 1) for i in range(1, n+1)},
                    revenues={i: 1 for i in range(1, n+1)}, vehicles={1: (32, 32, 1)}, costs={})
        result = solve(data, **arguments('Adaptive reheating'))
        validate_solution(data, result)
        ax, = self.draw(data, result)
        self.assertGreater(len(result.served), 128)
        self.assertEqual(len(ax.texts), 0)
        self.assertEqual(len(ax.collections[0].get_paths()), len(result.served))


if __name__ == '__main__':
    unittest.main()
