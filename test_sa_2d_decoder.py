import importlib.util
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sa_2d_decoder_backend import Decoder


ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location("mhkp_sa", ROOT / "3DMHKP-SA.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)
LIBRARY = os.environ.get("SA_2D_TEST_LIBRARY")


@unittest.skipUnless(LIBRARY, "set SA_2D_TEST_LIBRARY to the compiled C decoder")
class NativeDecoderTests(unittest.TestCase):
    def test_contact_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.txt"
            sol = {"order": [0, 1], "orient": [0, 0], "cont_order": [0]}
            for h, points, limit, expected in (
                (3, 1, 0, (2, 0, 0)),  # first-fit
                (3, 4, 0, (0, 2, 0)),  # left/top walls plus shared bottom edge
                (3, 4, 1, (2, 0, 0)),  # EP scan limit still applies
                (2, 4, 0, (2, 0, 0)),  # tied contact: bottom-left wins
            ):
                path.write_text(f"BOXES\n1 1 2 2 1 1\n2 1 2 {h} 1 1\nCONTAINERS\n1 1 6 5 1\n")
                inst = sa.build_instance(path, value_mode="flat", allow_rotations=False,
                                         contact_points=points)
                native = Decoder(inst, LIBRARY)
                placement, value = sa.decode(sol, inst, ep_limit=limit)
                self.assertEqual(placement[1][2], expected)
                self.assertEqual(sa.verify_placement(inst, placement), [])
                self.assertEqual(native.decode(sol, limit), (placement, value))
                scored, count = native.score(sol, limit)
                self.assertEqual(scored, value)
                self.assertEqual(native.packed_ids(count), set(placement))

    def test_library_name_does_not_shadow_python_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.txt"
            path.write_text("BOXES\n1 1 2 3 1 10\nCONTAINERS\n1 1 10 10 1\n")
            library = Path(tmp) / "sa_2d_decoder.so"
            shutil.copyfile(LIBRARY, library)
            env = os.environ.copy()
            env["SA_2D_DECODER_LIBRARY"] = str(library)
            env["PYTHONPATH"] = os.pathsep.join((tmp, str(ROOT)))
            code = (
                "import importlib.util, sys; "
                "spec = importlib.util.spec_from_file_location('sa', sys.argv[1]); "
                "sa = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(sa); "
                "inst = sa.build_instance(sys.argv[2], value_mode='flat'); "
                "assert '_native_2d_decoder' in inst"
            )
            subprocess.run([sys.executable, "-c", code, str(ROOT / "3DMHKP-SA.py"),
                            str(path)], env=env, cwd=tmp, check=True)

    def test_native_matches_python_for_random_packings(self):
        rng = random.Random(2026)
        for rotations in (False, True):
            for case in range(20):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "instance.txt"
                    rows = ["BOXES"]
                    for i in range(8):
                        w, h = rng.randint(1, 15), rng.randint(1, 15)
                        rows.append(f"{i + 1} {rng.randint(1, 4)} {w} {h} 1 {rng.randint(1, 99)}")
                    rows += ["CONTAINERS", "1 1 12 13 1"]
                    path.write_text("\n".join(rows) + "\n")
                    inst = sa.build_instance(path, value_mode="flat",
                                             allow_rotations=rotations)
                    native = Decoder(inst, LIBRARY)
                    n = len(inst["boxes"])
                    for limit in (0, 1, 2, -1):
                        for _ in range(5):
                            order = list(range(n))
                            rng.shuffle(order)
                            sol = {"order": order,
                                   "orient": [rng.randint(-5, 5) for _ in range(n)],
                                   "cont_order": [0]}
                            expected = sa.decode(sol, inst, ep_limit=limit)
                            actual = native.decode(sol, limit)
                            self.assertEqual(expected, actual, (rotations, case, limit))
                            self.assertEqual(sa.verify_placement(inst, actual[0]), [])

    def test_rejects_non_2d_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.txt"
            path.write_text("BOXES\n1 1 2 3 2 10\nCONTAINERS\n1 1 10 10 10\n")
            inst = sa.build_instance(path, value_mode="flat")
            with self.assertRaisesRegex(ValueError, "unit-height"):
                Decoder(inst, LIBRARY)

    def test_no_fitting_orientation_and_large_point_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.txt"
            path.write_text("BOXES\n1 2 20 30 1 10\nCONTAINERS\n1 1 10 10 1\n")
            inst = sa.build_instance(path, value_mode="flat")
            native = Decoder(inst, LIBRARY)
            sol = {"order": [0, 1], "orient": [0, 0], "cont_order": [0]}
            for limit in (0, 2**40, -(2**40)):
                self.assertEqual(sa.decode(sol, inst, ep_limit=limit),
                                 native.decode(sol, limit))

    def test_native_matches_beasley_instances(self):
        rng = random.Random(199)
        for dataset, index in ((1, 0), (2, 99), (3, 209)):
            lines = iter((ROOT / "Beasley" / f"ngcutfs{dataset}.txt").read_text().splitlines())
            total = int(next(lines))
            for instance in range(total):
                types = int(next(lines))
                width, height = map(int, next(lines).split())
                items = [tuple(map(int, next(lines).split())) for _ in range(types)]
                if instance == index:
                    break
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "instance.txt"
                rows = ["BOXES"]
                rows.extend(f"{i + 1} {copies} {w} {h} 1 {profit}"
                            for i, (w, h, minimum, copies, profit) in enumerate(items))
                rows += ["CONTAINERS", f"1 1 {width} {height} 1"]
                path.write_text("\n".join(rows) + "\n")
                inst = sa.build_instance(path, value_mode="flat")
                native = Decoder(inst, LIBRARY)
                n = len(inst["boxes"])
                for limit in (0, 1, 2):
                    order = list(range(n))
                    rng.shuffle(order)
                    sol = {"order": order, "orient": [rng.randrange(6) for _ in range(n)],
                           "cont_order": [0]}
                    self.assertEqual(sa.decode(sol, inst, ep_limit=limit),
                                     native.decode(sol, limit), (dataset, index, limit))

    def test_opt_in_matches_python_for_fixed_iteration_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.txt"
            path.write_text(
                "BOXES\n1 3 3 5 1 11\n2 4 2 4 1 7\n3 2 4 4 1 13\n"
                "CONTAINERS\n1 1 10 10 1\n")
            for rotations in (False, True):
                with patch.dict(os.environ, {"SA_2D_DECODER_LIBRARY": LIBRARY}):
                    native_inst = sa.build_instance(
                        path, value_mode="flat", allow_rotations=rotations,
                        contact_points=4 if rotations else 1)
                python_inst = sa.build_instance(
                    path, value_mode="flat", allow_rotations=rotations,
                    contact_points=4 if rotations else 1)
                for calibrate in (False, True):
                    random.seed(123)
                    python_best, python_stats = sa.simulated_annealing(
                        python_inst, max_iterations=300, time_limit=60, schedule="iter",
                        calibrate=calibrate, reheat_threshold=20, verbose=False)
                    random.seed(123)
                    native_best, native_stats = sa.simulated_annealing(
                        native_inst, max_iterations=300, time_limit=60, schedule="iter",
                        calibrate=calibrate, reheat_threshold=20, verbose=False)
                    self.assertEqual(python_best, native_best)
                    self.assertGreater(native_stats["reheats"], 0)
                    weights = native_stats["effective_move_weights"]
                    self.assertNotIn("container", weights)
                    self.assertEqual("orient" in weights, rotations)
                    self.assertEqual(native_stats["evaluated_neighbors_per_second"],
                                     (native_stats["accepted"] + native_stats["rejected"])
                                     / native_stats["elapsed"])
                    for key in ("iterations", "accepted", "rejected", "no_move", "reheats"):
                        self.assertEqual(python_stats[key], native_stats[key])


if __name__ == "__main__":
    unittest.main()
