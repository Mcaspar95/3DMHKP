import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).parent
SCRIPT = ROOT / "slurm_eg3d_SA_rot.sbatch"
WRAPPER = "slurm_eg3d_SA_rot_profiles.sbatch"


class RotationProfileTests(unittest.TestCase):
    def test_profile_weights(self):
        body = SCRIPT.read_text(encoding="utf-8").split("<<'PY'\n", 1)[1]
        start = body.index('move_profile = os.environ.get("EG3D_SA_MOVE_PROFILE"')
        end = body.index("\nseed = ", start)
        configure = compile(body[start:end], str(SCRIPT), "exec")
        base = {"other": 5}
        first = {**base, "relocate": 0, "swap": 1, "2opt": 1, "promote": 1,
                 "demote": 1, "orient": 4, "container": 0.0}
        second = {**first, "swap": 0, "2opt": 0}
        third = {**first, "2opt": 0, "promote": 0, "demote": 0}
        for profile, expected in ((None, first), ("tuned", first),
                                  ("s1_o1_p1_d1_o4", first),
                                  ("p1_d_1_o4", second), ("s1_o4", third)):
            with self.subTest(profile=profile):
                env = {} if profile is None else {"EG3D_SA_MOVE_PROFILE": profile}
                weights = dict(base)
                exec(configure, {"os": SimpleNamespace(environ=env),
                                 "sa": SimpleNamespace(MOVE_WEIGHTS=weights)})
                self.assertEqual(weights, expected)
        with self.assertRaises(SystemExit):
            exec(configure, {"os": SimpleNamespace(
                environ={"EG3D_SA_MOVE_PROFILE": "invalid"}),
                "sa": SimpleNamespace(MOVE_WEIGHTS=dict(base))})

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_array_routes_each_instance_to_all_profiles(self):
        command = r"""
exec() { printf '%s|%s|%s|%s\n' "$SLURM_ARRAY_TASK_ID" "$EG3D_SA_MOVE_PROFILE" "$EG3D_SA_RESULT_DIR" "$2"; }
export SLURM_SUBMIT_DIR=/submit SLURM_ARRAY_JOB_ID=123
for ((i=0; i<180; i++)); do
    ( export SLURM_ARRAY_TASK_ID="$i"; source ./slurm_eg3d_SA_rot_profiles.sbatch )
done
"""
        output = subprocess.run(["bash", "-s"], cwd=ROOT, input=command.encode(),
                                check=True, capture_output=True).stdout.decode().splitlines()
        self.assertEqual(len(output), 180)
        for i, line in enumerate(output):
            profile = ("s1_o1_p1_d1_o4", "p1_d_1_o4", "s1_o4")[i // 60]
            self.assertEqual(line.split("|"), [
                str(i % 60), profile, f"/submit/results_EG3D_SA_rot/123/{profile}",
                "/submit/slurm_eg3d_SA_rot.sbatch",
            ])

    @unittest.skipUnless(shutil.which("bash"), "bash is required")
    def test_invalid_array_id_fails(self):
        for task_id in ("-1", "180", "x", "01"):
            with self.subTest(task_id=task_id):
                command = f"export SLURM_ARRAY_TASK_ID='{task_id}'\nsource ./{WRAPPER}\n"
                result = subprocess.run(["bash", "-s"], cwd=ROOT, input=command.encode(),
                                        capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"Invalid array task ID", result.stderr)


if __name__ == "__main__":
    unittest.main()
