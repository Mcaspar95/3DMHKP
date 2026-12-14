"""Timed AnchorSA GUI options and native schedule handoffs."""
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from anchor_sa import anchor_repair_simulated_annealing
from gui import ANCHOR_SCHEDULES, SolverGUI
from instance_io import load_instance
from metaheuristics import validate_solution

ROOT = Path(__file__).resolve().parent


def arguments(label):
    def var(value):
        return SimpleNamespace(get=lambda: value)

    panel = SimpleNamespace(algorithm=var('Anchor-Repair SA'), param_vars={},
                            anchor_schedule=var(label), allow_unassigned=var(True),
                            show_population=var(False), seed=var('123'),
                            time_limit=var('0.4'), trucks=var('1'), gamma=var('0'))
    return SolverGUI._read_arguments(panel)[2]


class TimedAnchorTests(unittest.TestCase):
    def setUp(self):
        self.data = load_instance(ROOT / 'instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json')

    def test_schedules(self):
        for label, expected in [('Adaptive reheating', 31661.15), ('Relaxation', 727.0032900553551)]:
            with self.subTest(label=label):
                options = arguments(label)
                self.assertEqual(options['schedule'], ANCHOR_SCHEDULES[label])
                snapshots = []
                result = anchor_repair_simulated_annealing(
                    self.data, **options, iterations=1, progress_callback=snapshots.append)
                self.assertGreater(result.search_steps, 1)
                self.assertEqual(snapshots[0].temperature, expected)
                if label == 'Relaxation':
                    self.assertLess(result.temperature, expected)
                for sol in [*snapshots, result]:
                    validate_solution(self.data, sol)
                    self.assertGreaterEqual(result.revenue, sol.revenue)

    def test_stop_and_manual_mode(self):
        self.assertNotIn('schedule', arguments('Manual / cooperative'))
        opts = arguments('Relaxation')
        result = anchor_repair_simulated_annealing(
            self.data, **opts, stop_callback=lambda: True, allow_rotations=False)
        self.assertEqual(result.search_steps, 0)
        self.assertEqual(result.temperature, 727.0032900553551)

    def test_invalid_settings_do_not_silently_change_schedule(self):
        opts = arguments('Adaptive reheating')
        for change in (dict(time_limit=None), dict(time_limit=0), dict(time_limit=float('nan')),
                       dict(initial_temperature=2), dict(constructive_seed=True),
                       dict(population_size=2), dict(schedule='unknown')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                anchor_repair_simulated_annealing(self.data, **{**opts, **change})

    def test_clock_boundaries(self):
        # Feed elapsed times directly to the GUI engine without waiting an hour.
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'clock'
            subprocess.run(['cc', '-std=c99', '-I', ROOT, '-x', 'c', '-', '-lm', '-o', exe],
                           check=True, text=True, input=r"""
#include "native_anchor_core.c"
#include <assert.h>
int main(void) {
    Anchor a = {0};
    a.in.total = 633223;
    assert(na_start_timed(&a, 300, 0) == 31661.15 && a.stages == 1);
    na_start_timed(&a, 900, 0);
    assert(a.stages == 2);
    na_start_timed(&a, 43200, 0);
    assert(a.stages == 5 && a.plan[3].start == 3600 && a.plan[4].start == 10800);
    na_start_timed(&a, 3600, 0);
    assert(a.stages == 3 && a.plan[0].interval == 1./300.);
    for(int i=0; i<400; i++) update_temperature(&a,a.next_sample);
    assert(a.temperature == 31661.15 * .95);
    a.temperature = 10.;
    update_temperature(&a,a.start+299.);
    assert(a.stage == 0 && a.plateau.count == 1);
    update_temperature(&a,a.start+300.);
    assert(a.stage == 1 && a.temperature == 747.74331197038316);
    assert(a.plateau.count == 0 && a.plan[1].interval == .01);
    a.temperature = 2000.;
    update_temperature(&a,a.start+900.);
    assert(a.stage == 2 && a.temperature == 2000. && a.plan[2].interval == .04);
    a.in.total *= 2;
    na_start_timed(&a, 3600, 1);
    assert(a.stages == 20 && a.temperature == 2 * 727.00329005535514);
    update_temperature(&a,a.start+3420.);
    assert(a.stage == 19 && a.temperature == 2 * 208.27499119846189);
    return 0;
}
""")
            subprocess.run([exe], check=True)
