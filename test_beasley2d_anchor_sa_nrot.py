import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from beasley2d_instances import INSTANCE_COUNT, read_instances


ROOT = Path(__file__).parent
SCRIPT = ROOT / "slurm_beasley2d_SA_nrot.sbatch"


class BeasleyAnchorSATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = SCRIPT.read_text(encoding="utf-8")
        cls.array = re.search(r"^#SBATCH --array=(\d+)-(\d+)$", source, re.MULTILINE)
        cls.body = source.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        start = cls.body.index('sets = ("ngcutfs2"')
        end = cls.body.index("\nsource_file =", start)
        cls.mapping = compile(cls.body[start:end], str(SCRIPT), "exec")
        cls.source = source

    def map_task(self, task):
        namespace = {
            "INSTANCE_COUNT": INSTANCE_COUNT,
            "Path": Path,
            "math": math,
            "sys": SimpleNamespace(argv=["script", str(task), ".", "30"]),
        }
        exec(self.mapping, namespace)
        return namespace["name"]

    def test_array_covers_all_instances_once(self):
        self.assertIsNotNone(self.array)
        first, last = map(int, self.array.groups())
        actual = [self.map_task(task) for task in range(first, last + 1)]
        expected = {f"ngcutfs{dataset}-{index:03}"
                    for dataset in (1, 2, 3) for index in range(1, 211)}
        self.assertEqual(len(actual), 630)
        self.assertEqual(set(actual), expected)
        for task in (-1, 630):
            with self.subTest(task=task), self.assertRaises(ValueError):
                self.map_task(task)
        self.assertIn("${BEASLEY2D_ANCHOR_SA_SECONDS:-30}", self.source)

    @unittest.skipUnless(shutil.which("cc") and os.name != "nt", "requires a POSIX C compiler")
    def test_native_runs_with_small_and_large_instances(self):
        instances = read_instances(ROOT / "Beasley" / "ngcutfs2.txt")
        large_index = next(i for i, (_, _, boxes) in enumerate(instances) if len(boxes) == 4000)
        with tempfile.TemporaryDirectory() as work:
            env = dict(os.environ, SLURM_SUBMIT_DIR=str(ROOT))
            for task in (0, large_index):
                with self.subTest(task=task):
                    subprocess.run(
                        [sys.executable, "-c", self.body, str(task), work, "0.05"],
                        cwd=ROOT, env=env, check=True, capture_output=True, text=True,
                        timeout=120,
                    )
                    name = self.map_task(task)
                    result = json.loads((Path(work) / f"{name}.json").read_text())
                    self.assertEqual(result["item_count"], len(instances[task][2]))
                    self.assertEqual(result["status"], "complete")
                    self.assertFalse(result["allow_rotations"])
                    self.assertEqual(result["verification"], "ok")
                    self.assertEqual(result["time_limit_seconds"], 0.05)
                    self.assertEqual(result["history"][-1]["value"], result["value"])

    @unittest.skipUnless(shutil.which("cc") and os.name != "nt", "requires a POSIX C compiler")
    def test_native_default_limit_is_preserved(self):
        source = ROOT / "3dkp_wendt1412" / "native_anchor_sa" / "src" / "anchor_sa.c"
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            executable = work / "anchor_sa"
            subprocess.run(
                ["cc", "-O3", "-std=c99", "-ffp-contract=off", str(source),
                 "-lm", "-o", str(executable)],
                check=True, capture_output=True, text=True, timeout=120,
            )
            input_path = work / "input.txt"
            input_path.write_text("1025 1 1\n", encoding="utf-8")
            run = subprocess.run(
                [str(executable), "--input", str(input_path), "--output", str(work / "run"),
                 "--seed", "1", "--seconds", "0.05", "--no-rotations"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Expected 1 to 1024 boxes", run.stderr)


if __name__ == "__main__":
    unittest.main()
