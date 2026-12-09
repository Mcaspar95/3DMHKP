import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).parent


class EG2DSAProfileTests(unittest.TestCase):
    def test_move_profiles(self):
        for name in ("slurm_eg2d_SA_rot.sbatch", "slurm_eg2d_SA_nrot.sbatch"):
            script = ROOT / name
            body = script.read_text(encoding="utf-8").rsplit("python3 - <<'PY'\n", 1)[1]
            start = body.index('move_profile = os.environ.get("EG2D_SA_MOVE_PROFILE"')
            end = body.index("\nwidth, height, items", start)
            configure = compile(body[start:end], str(script), "exec")
            base = {"relocate": 0.5, "2opt": 0, "swap": 1, "other": 2}
            orient2 = {**base, "relocate": 0, "swap": 1, "2opt": 1, "promote": 1,
                       "demote": 1, "orient": 2, "container": 0.0}
            for profile, expected in ((None, base), ("baseline", base), ("orient2", orient2)):
                with self.subTest(script=name, profile=profile):
                    env = {} if profile is None else {"EG2D_SA_MOVE_PROFILE": profile}
                    weights = dict(base)
                    exec(configure, {"os": SimpleNamespace(environ=env),
                                     "sa": SimpleNamespace(MOVE_WEIGHTS=weights)})
                    self.assertEqual(weights, expected)
            with self.subTest(script=name), self.assertRaises(SystemExit):
                exec(configure, {"os": SimpleNamespace(
                    environ={"EG2D_SA_MOVE_PROFILE": "invalid"}),
                    "sa": SimpleNamespace(MOVE_WEIGHTS=dict(base))})


if __name__ == "__main__":
    unittest.main()
