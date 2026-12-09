import re
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).parent
SCRIPT = ROOT / "slurm_beasley2d_SA_rot.sbatch"


class RotationArrayMappingTests(unittest.TestCase):
    def setUp(self):
        source = SCRIPT.read_text(encoding="utf-8")
        array = re.search(r"^#SBATCH --array=(\d+)-(\d+)$", source, re.MULTILINE)
        self.assertIsNotNone(array)
        self.first, self.last = map(int, array.groups())
        body = source.rsplit("python3 - <<'PY'\n", 1)[1]
        start = body.index('instance_id = int(os.environ["SLURM_ARRAY_TASK_ID"])')
        end = body.index("\nspec = importlib.util.spec_from_file_location", start)
        self.mapping = compile(body[start:end], str(SCRIPT), "exec")

    def map_task(self, task_id):
        namespace = {"os": SimpleNamespace(
            environ={"SLURM_ARRAY_TASK_ID": str(task_id)})}
        exec(self.mapping, namespace)
        return namespace["instance_stem"]

    def test_array_covers_each_instance_once(self):
        mapped = [self.map_task(i) for i in range(self.first, self.last + 1)]
        expected = {f"ngcutfs{dataset}-{i:03}"
                    for dataset in (1, 2, 3) for i in range(1, 211)}
        self.assertEqual(len(mapped), len(expected))
        self.assertEqual(set(mapped), expected)
        self.assertEqual(self.map_task(0), "ngcutfs2-001")
        self.assertEqual(self.map_task(210), "ngcutfs3-001")
        self.assertEqual(self.map_task(420), "ngcutfs1-001")

    def test_out_of_range_ids_fail(self):
        for task_id in (-1, 630):
            with self.subTest(task_id=task_id), self.assertRaises(SystemExit):
                self.map_task(task_id)

    def test_fixed_orientation_array_covers_each_instance_once(self):
        script = ROOT / "slurm_beasley2d_SA.sbatch"
        source = script.read_text(encoding="utf-8")
        array = re.search(r"^#SBATCH --array=(\d+)-(\d+)$", source, re.MULTILINE)
        self.assertIsNotNone(array)
        first, last = map(int, array.groups())
        body = source.rsplit("python3 - <<'PY'\n", 1)[1]
        start = body.index('instance_id = int(os.environ["SLURM_ARRAY_TASK_ID"])')
        end = body.index("\nspec = importlib.util.spec_from_file_location", start)
        mapping = compile(body[start:end], str(script), "exec")
        mapped = []
        for task_id in range(first, last + 1):
            namespace = {"os": SimpleNamespace(
                environ={"SLURM_ARRAY_TASK_ID": str(task_id)})}
            exec(mapping, namespace)
            mapped.append(namespace["instance_stem"])
        expected = {f"ngcutfs{dataset}-{i:03}"
                    for dataset in (1, 2, 3) for i in range(1, 211)}
        self.assertEqual(len(mapped), len(expected))
        self.assertEqual(set(mapped), expected)
        for task_id, stem in ((0, "ngcutfs2-001"), (210, "ngcutfs3-001"),
                              (420, "ngcutfs1-001"), (629, "ngcutfs1-210")):
            self.assertEqual(mapped[task_id - first], stem)
        for task_id in (-1, 630):
            with self.subTest(task_id=task_id), self.assertRaises(SystemExit):
                exec(mapping, {"os": SimpleNamespace(
                    environ={"SLURM_ARRAY_TASK_ID": str(task_id)})})

    def test_fixed_orientation_move_profile_is_opt_in(self):
        script = ROOT / "slurm_beasley2d_SA.sbatch"
        body = script.read_text(encoding="utf-8").rsplit("python3 - <<'PY'\n", 1)[1]
        start = body.index('move_profile = os.environ.get("BEASLEY_SA_MOVE_PROFILE"')
        end = body.index("\ninstance_file = BASE", start)
        configure = compile(body[start:end], str(script), "exec")
        for profile in (None, "baseline", "2opt"):
            with self.subTest(profile=profile):
                env = {} if profile is None else {"BEASLEY_SA_MOVE_PROFILE": profile}
                weights = {"relocate": 0.0, "2opt": 0.0, "swap": 1.0}
                namespace = {"os": SimpleNamespace(environ=env),
                             "sa": SimpleNamespace(MOVE_WEIGHTS=weights)}
                exec(configure, namespace)
                self.assertEqual(weights["2opt"], 1.0 if profile == "2opt" else 0.0)
                self.assertEqual(weights["relocate"], 0.0)
                self.assertEqual(weights["swap"], 1.0)
        with self.assertRaises(SystemExit):
            exec(configure, {"os": SimpleNamespace(
                environ={"BEASLEY_SA_MOVE_PROFILE": "invalid"}),
                "sa": SimpleNamespace(MOVE_WEIGHTS={})})

    def test_orient2_profile_in_both_scripts(self):
        for script in (SCRIPT, ROOT / "slurm_beasley2d_SA_nrot.sbatch"):
            body = script.read_text(encoding="utf-8").rsplit("python3 - <<'PY'\n", 1)[1]
            start = body.index('move_profile = os.environ.get("BEASLEY_SA_MOVE_PROFILE"')
            end = body.index("\ninstance_file = BASE", start)
            configure = compile(body[start:end], str(script), "exec")
            weights = {"other": 2.0}
            exec(configure, {"os": SimpleNamespace(
                environ={"BEASLEY_SA_MOVE_PROFILE": "orient2"}),
                "sa": SimpleNamespace(MOVE_WEIGHTS=weights)})
            self.assertEqual(weights, {"other": 2.0, "relocate": 0, "swap": 1,
                                       "2opt": 1, "promote": 1, "demote": 1,
                                       "orient": 2, "container": 0.0})

    def test_rotation_move_profiles(self):
        body = SCRIPT.read_text(encoding="utf-8").rsplit("python3 - <<'PY'\n", 1)[1]
        start = body.index('move_profile = os.environ.get("BEASLEY_SA_MOVE_PROFILE"')
        end = body.index("\ninstance_file = BASE", start)
        configure = compile(body[start:end], str(SCRIPT), "exec")
        base = {"relocate": 0.0, "2opt": 0.0, "swap": 1.0, "other": 2.0}
        tuned = {**base, "relocate": 0, "swap": 0.25, "2opt": 0.25,
                 "promote": 1, "demote": 1, "orient": 0.0, "container": 0.0}
        for profile, expected in ((None, tuned), ("tuned", tuned),
                                  ("baseline", base), ("2opt", {**base, "2opt": 1.0})):
            with self.subTest(profile=profile):
                env = {} if profile is None else {"BEASLEY_SA_MOVE_PROFILE": profile}
                weights = dict(base)
                exec(configure, {"os": SimpleNamespace(environ=env),
                                 "sa": SimpleNamespace(MOVE_WEIGHTS=weights)})
                self.assertEqual(weights, expected)
        with self.assertRaises(SystemExit):
            exec(configure, {"os": SimpleNamespace(
                environ={"BEASLEY_SA_MOVE_PROFILE": "invalid"}),
                "sa": SimpleNamespace(MOVE_WEIGHTS={})})

    def test_seed_offset_preserves_default_and_validates_input(self):
        for script in (SCRIPT, ROOT / "slurm_beasley2d_SA.sbatch"):
            body = script.read_text(encoding="utf-8").rsplit("python3 - <<'PY'\n", 1)[1]
            start = body.index('    try:\n        seed_offset = int(os.environ.get(')
            end = body.index("\n    random.seed(seed)", start)
            configure = compile(textwrap.dedent(body[start:end]), str(script), "exec")
            for offset, expected in ((None, 10_000_042), ("1000", 10_001_042)):
                with self.subTest(script=script.name, offset=offset):
                    env = {} if offset is None else {"BEASLEY_SA_SEED_OFFSET": offset}
                    namespace = {"os": SimpleNamespace(environ=env), "instance_id": 42}
                    exec(configure, namespace)
                    self.assertEqual(namespace["seed"], expected)
            with self.assertRaises(SystemExit):
                exec(configure, {"os": SimpleNamespace(
                    environ={"BEASLEY_SA_SEED_OFFSET": "invalid"}), "instance_id": 42})


if __name__ == "__main__":
    unittest.main()
