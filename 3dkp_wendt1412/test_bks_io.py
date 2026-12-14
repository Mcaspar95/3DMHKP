import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bks_io import load_bks, save_bks
from instance_io import load_instance
from metaheuristics import genetic_algorithm
from gui import SolverGUI

ROOT = Path(__file__).resolve().parent
BKS = ROOT / 'instances/TRP/E-n51-29.all-50.bks.json'


class BKSLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / BKS.name
        (self.path.parent / 'E-n51-29.json').write_bytes(BKS.with_name('E-n51-29.json').read_bytes())
        self.raw = json.loads(BKS.read_text())

    def load(self):
        self.path.write_text(json.dumps(self.raw))
        return load_bks(self.path)

    def test_full_solution_and_portability(self):
        instance, solution = self.load()
        self.assertEqual(solution.served, list(range(1, 51)))
        self.assertEqual(solution.objective, 13840)
        self.assertEqual(solution.travel_cost, 660)
        self.assertEqual(instance['source'], str((self.path.parent / 'E-n51-29.json').resolve()))
        self.assertEqual([sum(instance['weights'][p.customer] for p in boxes)
                          for boxes in solution.packing.values()], [157,159,143,158,160])

    def test_rejects_invalid_saved_solutions(self):
        original = copy.deepcopy(self.raw)
        def rotation(r): r['solution']['packing']['1'][0]['dims'] = [1,1,1]
        def overlap(r): r['solution']['packing']['1'][1]['position'] = [0,0,0]
        def outside(r): r['solution']['packing']['1'][0]['position'] = [-1,0,0]
        def nonfinite(r): r['solution']['packing']['1'][0]['position'] = [float('nan'),0,0]
        def duplicate(r): r['solution']['routes']['1'].insert(1,5)
        def total(r): r['solution']['objective'] += 1
        def fingerprint(r): r['instance_sha256'] = 'wrong'
        for mutate in (rotation, overlap, outside, nonfinite, duplicate, total, fingerprint):
            with self.subTest(case=mutate.__name__):
                self.raw = copy.deepcopy(original)
                mutate(self.raw)
                with self.assertRaises(ValueError): self.load()

    def test_save_heuristic_round_trip_with_overrides(self):
        source = ROOT / 'instances/trickpack_first11.json'
        instance = load_instance(source, m=3, gamma=0.25)
        solution = genetic_algorithm(instance, generations=2, population_size=4, seed=42)
        save_bks(self.path, instance, solution)
        restored, result = load_bks(self.path)
        self.assertEqual(restored['m'], 3)
        self.assertEqual(restored['gamma'], 0.25)
        self.assertEqual(result.routes, solution.routes)
        self.assertEqual(result.packing, solution.packing)
        self.assertAlmostEqual(result.objective, solution.objective)
        self.assertFalse(Path(json.loads(self.path.read_text())['instance']).is_absolute())

    def test_invalid_save_preserves_existing_file(self):
        instance, solution = self.load()
        original = self.path.read_bytes()
        solution.objective += 1
        with self.assertRaises(ValueError):
            save_bks(self.path, instance, solution)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()),
                         sorted([self.path.name, 'E-n51-29.json']))

    def test_save_rejects_changed_or_overwritten_instance(self):
        instance, solution = self.load()
        source = Path(instance['source'])
        with self.assertRaises(ValueError):
            save_bks(source, instance, solution)
        raw = json.loads(source.read_text())
        raw['revenues']['1'] += 1
        source.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            save_bks(self.path, instance, solution)

    def test_gui_save_and_reload(self):
        instance, solution = self.load()
        gui = self.fake_gui()
        gui.instance = instance
        gui.current_solution = solution
        # Editable configuration fields must not affect the saved run.
        gui.instance_path.get.return_value = 'another-instance.json'
        with patch('gui.filedialog.asksaveasfilename', return_value=str(self.path)):
            SolverGUI._save_bks(gui)
        _, restored = load_bks(self.path)
        self.assertEqual(restored.packing, solution.packing)
        self.assertIn('Saved BKS:', gui._append_status.call_args.args[0])

    def test_gui_save_guards_and_cancel(self):
        instance, solution = self.load()
        gui = self.fake_gui()
        gui.instance = instance
        gui.current_solution = solution
        with patch('gui.filedialog.asksaveasfilename', return_value='') as dialog, \
                patch('gui.messagebox.showinfo'), patch('gui.save_bks') as writer:
            gui.running = True
            SolverGUI._save_bks(gui)
            gui.running = False
            gui.current_solution = None
            SolverGUI._save_bks(gui)
            gui.current_solution = solution
            solution.is_feasible = False
            SolverGUI._save_bks(gui)
            dialog.assert_not_called()
            solution.is_feasible = True
            SolverGUI._save_bks(gui)
            dialog.assert_called_once()
            writer.assert_not_called()

    def test_gui_saves_feasible_archive_and_reports_errors(self):
        instance, solution = self.load()
        gui = self.fake_gui()
        gui.instance = instance
        gui.current_solution = copy.copy(solution)
        gui.current_solution.is_feasible = False
        gui.current_solution.best_feasible_solution = solution
        with patch('gui.filedialog.asksaveasfilename', return_value=str(self.path)), \
                patch('gui.save_bks', side_effect=OSError('read-only')) as writer, \
                patch('gui.messagebox.showerror') as error:
            SolverGUI._save_bks(gui)
        writer.assert_called_once_with(str(self.path), instance, solution)
        error.assert_called_once_with('Unable to save BKS', 'read-only')
        gui._append_status.assert_not_called()

    def fake_gui(self):
        return SimpleNamespace(running=False, population_frames=[],
            instance_path=Mock(get=lambda:str(BKS.with_name('E-n51-29.json'))),
            trucks=Mock(),gamma=Mock(),instance=None,progress_tab=object(),
            control_notebook=Mock(),_clear_status=Mock(),_append_status=Mock(),_draw_solution=Mock())

    def test_gui_load_and_progress_format(self):
        self.load()
        gui=self.fake_gui()
        with patch('gui.filedialog.askopenfilename',return_value=str(self.path)):
            SolverGUI._load_bks(gui)
        gui.trucks.set.assert_called_once_with('5')
        gui.gamma.set.assert_called_once_with('1.0')
        solution=gui._draw_solution.call_args.args[0]
        self.assertEqual(len(solution.served),50)
        SolverGUI._record_progress(gui,solution)
        self.assertIn('served 50',gui._append_status.call_args.args[0])

    def test_gui_invalid_or_cancelled_preserves_display(self):
        gui=self.fake_gui()
        for filename in ('',str(self.path)):
            with patch('gui.filedialog.askopenfilename',return_value=filename), patch('gui.messagebox.showerror'):
                SolverGUI._load_bks(gui)
        gui._draw_solution.assert_not_called()
        self.assertIsNone(gui.instance)

    def test_gui_blocks_load_during_solver(self):
        gui=self.fake_gui(); gui.running=True
        with patch('gui.filedialog.askopenfilename') as dialog, patch('gui.messagebox.showinfo'):
            SolverGUI._load_bks(gui)
        dialog.assert_not_called()

if __name__ == '__main__':
    unittest.main()
