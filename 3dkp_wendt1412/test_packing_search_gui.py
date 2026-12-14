"""Integration checks for the same subprocess and witness path used by Tk."""
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from bks_io import load_bks, save_bks
from instance_io import load_instance
from packing_search_gui import MODELS, prepare_search, run_search

EP3 = Path(__file__).parent / "instances/Pisinger_Egeblad_09/ep3-20-F-C-50.json"


class PackingSearchGUI(unittest.TestCase):
    def setUp(self):
        self.data = load_instance(EP3)
        self.data["allow_rotations"] = False

    def test_ep3_reference_and_saved_witness(self):
        with patch.dict(os.environ, PACKING_BOUNDS_BACKEND="python",
                        PACKING_BOUNDS_REUSE_LP="0", PACKING_BOUNDS_COMPACT_LP="0"):
            for model in MODELS.values():
                with self.subTest(model=model), tempfile.TemporaryDirectory() as d:
                    s = run_search(self.data, model, 30, threading.Event(), lambda e: None)
                    self.assertEqual((s.objective, s.objective_upper_bound, s.solver_status),
                                     (71816, 71816, "OPTIMAL"))
                    path = Path(d) / "packing.bks.json"
                    save_bks(path, self.data, s)
                    _, restored = load_bks(path)
                    self.assertEqual(restored.packing, s.packing)

    def test_excluded_items_and_rotation_use_original_ids(self):
        data = dict(self.data, items={4: (3, 1, 1), 9: (1, 1, 1)}, vehicles={1: (1, 1, 3)},
                    revenues={4: 10, 9: 2}, n=2)
        for model in MODELS.values():
            for rotate, expected in [(False, [9]), (True, [4])]:
                with self.subTest(model=model, rotate=rotate):
                    data["allow_rotations"] = rotate
                    s = run_search(data, model, 10, threading.Event(), lambda e: None)
                    self.assertEqual(s.served, expected)
                    self.assertEqual(s.packing[1][0].customer, expected[0])

    def test_unsupported_objectives_and_limits(self):
        for changes in (dict(gamma=1), dict(weights={1: 1}), dict(m=2),
                        dict(revenues={**self.data["revenues"], 1: 0.1})):
            with self.assertRaises(ValueError):
                prepare_search(dict(self.data, **changes), 3600)
        for seconds in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                prepare_search(self.data, seconds)

    def test_cancel_does_not_publish_a_proof(self):
        stop = threading.Event()
        stop.set()
        self.assertIsNone(run_search(self.data, "integrated", 3600, stop, self.fail))
