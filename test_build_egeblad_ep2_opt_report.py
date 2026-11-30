import tempfile
import unittest
from pathlib import Path

import build_egeblad_ep2_opt_report as report


class EG2DReportTests(unittest.TestCase):
    def test_parse_log_extracts_fields(self):
        text = """
Explored 57558 nodes (505685 simplex iterations) in 8.29 seconds (9.09 work units)
Optimal solution found (tolerance 0.00e+00)
Best objective 6.340000000000e+03, best bound 6.340000000000e+03, gap 0.0000%
Result written to /home/mcaspar/3DMHKP/results_EG2D_opt/ep2-30-D-C-25.json
""".strip()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "slurm-1_0.out"
            path.write_text(text, encoding="utf-8")
            row = report.parse_log(path)
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row.instance, "ep2-30-D-C-25")
        self.assertEqual(row.n, 30)
        self.assertTrue(row.proven_optimal)
        self.assertAlmostEqual(row.best, 6340.0)
        self.assertAlmostEqual(row.upper_bound, 6340.0)
        self.assertAlmostEqual(row.gap_pct, 0.0)
        self.assertAlmostEqual(row.runtime_s or 0.0, 8.29)

    def test_gather_records_deduplicates_instances(self):
        first = """
Best objective 1.000000000000e+02, best bound 1.100000000000e+02, gap 10.0000%
Result written to /home/mcaspar/3DMHKP/results_EG2D_opt/ep2-50-S-R-75.json
""".strip()
        second = """
Optimal solution found (tolerance 0.00e+00)
Best objective 1.200000000000e+02, best bound 1.200000000000e+02, gap 0.0000%
Result written to /home/mcaspar/3DMHKP/results_EG2D_opt/ep2-50-S-R-75.json
""".strip()
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "slurm-a.out"
            p2 = Path(d) / "slurm-b.out"
            p1.write_text(first, encoding="utf-8")
            p2.write_text(second, encoding="utf-8")
            rows = report.gather_records(Path(d))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].best, 120.0)
        self.assertTrue(rows[0].proven_optimal)


if __name__ == "__main__":
    unittest.main()
