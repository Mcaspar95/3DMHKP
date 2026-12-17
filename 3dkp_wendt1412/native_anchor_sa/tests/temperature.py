"""Regression tests for the standalone controller and its explicit overrides."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from audit import audit_run,load_input


class TemperatureTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work=Path(tmp.name)
        self.inp=root/'inputs/ep3-20-L-C-90.txt'
        self.exe=root/'anchor_sa'

    def solve(self,*args):
        path=self.work/'out'
        subprocess.run([self.exe,'--input',self.inp,'--seconds','1',
                        '--output',path,*args],check=True,capture_output=True)
        audit_run(path,self.inp,1)
        return json.loads((path/'result.json').read_text())

    def test_planar_audit(self):
        self.inp=root/'inputs/rectangles-12.txt'
        for rotate in (True,False):
            path=self.work/str(rotate)
            subprocess.run([self.exe,'--input',self.inp,'--seconds','.15','--output',path,
                            *([] if rotate else ['--no-rotations'])],check=True,capture_output=True)
            audit_run(path,self.inp,.15)
            result=json.loads((path/'result.json').read_text())
            self.assertEqual(result['dimensions'],2)
            self.assertEqual(result['rotations'],rotate)

    def test_default(self):
        r=self.solve()
        ratio=sum(item['profit'] for item in load_input(self.inp)['items'].values())/633223
        self.assertEqual(r['annealing_policy'],'staged_reheating')
        self.assertEqual(r['stage_plan'],[dict(start=0,interval=1/300,target=31661.15*ratio)])
        self.assertGreater(r['cooling_samples'],0)

    def test_conflicting_controls(self):
        for other in (['--adaptive'],['--temperature','100'],['--iterations','5']):
            cmd=[self.exe,'--input',self.inp,'--output',self.work/'out','--relaxation',*other]
            if other[0]!='--iterations':cmd.extend(['--seconds','1'])
            result=subprocess.run(cmd,capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse((self.work/'out').exists())

    def test_relaxation(self):
        r=self.solve('--relaxation')
        self.assertEqual(r['annealing_policy'],'relaxation_total')
        self.assertEqual(r['stages_entered'],20)
        ratio=sum(item['profit'] for item in load_input(self.inp)['items'].values())/633223
        self.assertEqual(r['stage_plan'][0]['target'],727.0032900553551*ratio)
        self.assertEqual(r['final_temperature'],208.2749911984619*ratio)
        self.assertEqual(r['cooling_samples'],0)

    def test_adaptive(self):
        self.assertEqual(self.solve('--adaptive')['annealing_policy'],'monotone')

    def test_reheat(self):
        plan=self.work/'plan'
        plan.write_text('0 0.01 100\n0.5 0.01 50\n')
        self.assertEqual(self.solve('--reheat-plan',plan)['final_temperature'],100)

    def test_fixed(self):
        plan=self.work/'plan'
        plan.write_text('0 0.01 100\n0.5 0.01 50\n')
        self.assertEqual(self.solve('--temperature-plan',plan)['final_temperature'],50)


if __name__=='__main__':
    unittest.main()
