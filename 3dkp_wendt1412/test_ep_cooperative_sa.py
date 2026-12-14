import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from benchmark_ep_cooperative import validate_layout,validate_run
from ep_paper_sa import ROOT,INSTANCE,encode,load_instance


class CooperativePopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.folder=Path(cls.temp.name);cls.binary=str(cls.folder/'solver')
        subprocess.run(['c++','-std=c++17','-O3',str(ROOT/'ep_cooperative_sa.cpp'),'-o',cls.binary],check=True)
        cls.instance=load_instance(INSTANCE,m=1,gamma=0)
        # Directly exercise the same C++ cooperative operator used by the solver.
        harness=cls.folder/'operator.cpp'
        harness.write_text('#define EP_COOP_LIBRARY\n#include "'+str(ROOT/'ep_cooperative_sa.cpp')+'"\n'+r'''
int main(){Genotype recipient,donor;
recipient.seq={std::vector<int>{0,1,2,3},std::vector<int>{3,2,1,0},std::vector<int>{1,3,0,2}};
donor.seq={std::vector<int>{2,0,3,1},std::vector<int>{0,1,2,3},std::vector<int>{3,1,2,0}};
recipient.dims=std::vector<Point>(4,Point{1,2,3});donor.dims=std::vector<Point>(4,Point{3,1,2});
auto out=import_box(recipient,donor,2,true);std::cout<<'{';print_genotype(out);std::cout<<'}';}
''')
        cls.operator=str(cls.folder/'operator')
        subprocess.run(['c++','-std=c++17','-O3',str(harness),'-o',cls.operator],check=True)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def search(self,pop=5,coop=True,rot=False,prob=.1,instance=None):
        data=instance or self.instance
        row=json.loads(subprocess.check_output([self.binary,'30','2',str(pop),str(int(coop)),str(int(rot)),'5','100',str(prob)],input=encode(data),text=True))
        validate_run(data,row)
        return row
    def test_peer_predecessors_and_orientation_import(self):
        r=json.loads(subprocess.check_output([self.operator],text=True))
        self.assertEqual(r['genome'],[[2,0,1,3],[3,1,2,0],[1,2,3,0]])
        self.assertEqual(r['dimensions'][2],[3,1,2])
        self.assertTrue(all(r['dimensions'][i]==[1,2,3] for i in [0,1,3]))
    def test_cooperation_activity_and_repeatability(self):
        a=self.search(coop=True,prob=1);b=self.search(coop=True,prob=1)
        self.assertEqual(a['genome'],b['genome']);self.assertEqual(a['dimensions'],b['dimensions'])
        self.assertEqual(a['local_steps'],5*5*100)
        self.assertEqual(a['coop_attempts'],5*5)
        self.assertGreater(a['coop_accepted'],0)
        self.assertGreater(a['coop_attempts']-a['coop_noops'],0)
    def test_zero_cooperation_control_and_nested_initialization(self):
        a=self.search(coop=False);b=self.search(coop=True,prob=0);c=self.search(pop=10,coop=False)
        self.assertEqual(a['genome'],b['genome'])
        self.assertEqual(a['initial_objectives'],c['initial_objectives'][:5])
        self.assertEqual(a['coop_attempts'],0)
    def test_rotation_recovers_otherwise_impossible_box(self):
        data=dict(m=1,gamma=0,vehicles={1:(1,2,1)},items={1:(2,1,1)},revenues={1:10})
        fixed=self.search(instance=data,rot=False);rotated=self.search(instance=data,rot=True)
        self.assertEqual(fixed['objective'],0)
        self.assertEqual(rotated['objective'],10)
        self.assertEqual(rotated['dimensions'],[[1,2,1]])
        self.assertGreater(rotated['rotation_moves'],0)
        self.assertEqual(fixed['initial_objectives'],rotated['initial_objectives'])
        with self.assertRaises(AssertionError):validate_layout(data,rotated,False)
    def test_rotation_population_on_ep60(self):
        row=self.search(rot=True,coop=True,prob=1)
        self.assertGreater(row['rotation_moves'],0)
        self.assertEqual(len(row['final_chains']),5)


if __name__=='__main__':unittest.main()
