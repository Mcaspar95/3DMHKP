import importlib.util
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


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

    def test_move_sampling_limits_random_draws_for_large_pools(self):
        class CountingRandom(random.Random):
            def __init__(self):
                super().__init__(123)
                self.draws = 0

            def _randbelow(self, n):
                self.draws += 1
                return super()._randbelow(n)

        n = 1000
        inst = {"boxes": [{"type": i, "orientations": [(1, 1, 1)]}
                          for i in range(n)]}
        for sampler, packed in ((sa.sample_promote_move, {0}),
                                (sa.sample_demote_move, set(range(n - 1)))):
            sol = {"order": list(range(n)), "orient": [0] * n, "packed": packed}
            rng = CountingRandom()
            with patch.object(sa, "random", rng):
                move = sampler(sol, inst)
            self.assertIsNotNone(move)
            self.assertLess(rng.draws, 40)
            if move["type"] == "promote":
                self.assertNotIn(sol["order"][move["src"]], packed)
                self.assertLess(move["dst"], move["src"])
            else:
                self.assertIn(sol["order"][move["src"]], packed)
                self.assertGreater(move["dst"], move["src"])

    def test_move_sampling_handles_boundary_only_candidates(self):
        inst = {"boxes": [{"type": 0, "orientations": [(1, 1, 1)]},
                          {"type": 1, "orientations": [(1, 1, 1)]}]}
        sol = {"order": [0, 1], "orient": [0, 0], "packed": {1}}
        self.assertIsNone(sa.sample_promote_move(sol, inst))
        self.assertIsNone(sa.sample_demote_move(sol, inst))


if __name__ == "__main__":
    unittest.main()
