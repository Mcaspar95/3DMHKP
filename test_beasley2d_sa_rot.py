import re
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


if __name__ == "__main__":
    unittest.main()
