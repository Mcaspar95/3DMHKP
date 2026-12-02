import importlib.util
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).parent
spec = importlib.util.spec_from_file_location("mhkp_sa", ROOT / "3DMHKP-SA.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)


class FixedOrientationTests(unittest.TestCase):
    def test_only_original_orientation_is_available_to_decoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.txt"
            path.write_text(
                "BOXES\n1 1 2 3 1 10\nCONTAINERS\n1 1 3 2 1\n",
                encoding="utf-8",
            )
            rotating = sa.build_instance(path, value_mode="flat")
            fixed = sa.build_instance(path, value_mode="flat",
                                      allow_rotations=False)

            self.assertEqual(fixed["boxes"][0]["orientations"], [(2, 3, 1)])
            self.assertEqual(fixed["compat"][0], set())
            self.assertEqual(sa.build_initial_solution(fixed)["value"], 0)
            self.assertEqual(sa.build_initial_solution(rotating)["value"], 10)


if __name__ == "__main__":
    unittest.main()
