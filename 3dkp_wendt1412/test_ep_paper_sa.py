import itertools
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from ep_paper_sa import ROOT, INSTANCE, encode, reference_decode, validate_record, verify_source
from instance_io import load_instance
from metaheuristics import Decoder


class PaperReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.binary = str(Path(cls.temp.name)/'ep_paper_sa')
        subprocess.run(['c++','-std=c++17','-O3',str(ROOT/'ep_paper_sa.cpp'),'-o',cls.binary],check=True)
        cls.instance=load_instance(INSTANCE,m=1,gamma=0)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def call(self, instance, args, extra=''):
        return json.loads(subprocess.check_output([self.binary,*map(str,args)],input=encode(instance)+extra,text=True))

    def test_original_data_and_exact_relaxation(self):
        verify_source(self.instance,INSTANCE.with_suffix('.3kp'))
        self.assertEqual(self.call(self.instance,['relax']),dict(upper_bound=604852,n1=55))

    def test_shading_native_reference_feasibility_and_unshaded_equivalence(self):
        rng=random.Random(19)
        decoder=Decoder(self.instance,allow_rotations=False)
        changed=0
        for _ in range(40):
            genome=[rng.sample(range(60),60) for _ in range(3)]
            extra='\n'.join(' '.join(map(str,s)) for s in genome)+'\n'
            plain=self.call(self.instance,['decode',0],extra)
            shaded=self.call(self.instance,['decode',1],extra)
            _,_,positions=decoder._sequence_triple_state(decoder.customers,self.instance['vehicles'][1],(*map(tuple,genome),(0,)*60))
            self.assertEqual(plain['positions'],[list(positions[i]) for i in range(60)])
            self.assertEqual(shaded['positions'],reference_decode(self.instance,genome))
            changed+=shaded['positions']!=plain['positions']
            # Validate all boxes, including those outside the container, for overlaps.
            dims=[self.instance['items'][i] for i in sorted(self.instance['items'])]
            pos=shaded['positions']
            for i,j in itertools.combinations(range(60),2):
                self.assertFalse(all(pos[i][a]<pos[j][a]+dims[j][a] and pos[j][a]<pos[i][a]+dims[i][a] for a in range(3)))
        self.assertGreater(changed,0)

    def test_search_reproducible_and_valid(self):
        for classes in [5,7]:
            args=['search',30,3,55,classes,1,5000]
            a=self.call(self.instance,args)
            b=self.call(self.instance,args)
            validate_record(self.instance,a,True)
            self.assertEqual(a['genome'],b['genome'])
            self.assertEqual(a['steps'],5000)
            self.assertEqual((a['t0'],a['ts']),(605,3025))
            self.assertEqual(a['accepted'],b['accepted'])
            self.assertGreaterEqual(a['objective'],a['initial_objective'])

    def test_zero_profit_and_single_item(self):
        data=dict(m=1,gamma=0,vehicles={1:(1,1,1)},items={1:(2,2,2),2:(2,2,2)},revenues={1:1,2:1})
        a=self.call(data,['search',1,1,1,7,1,50])
        self.assertEqual(a['objective'],0)
        self.assertEqual(a['accepted_equal'],50)
        validate_record(data,a,True)


if __name__=='__main__':
    unittest.main()
