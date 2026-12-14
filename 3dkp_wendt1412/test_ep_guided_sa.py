import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from ep_paper_sa import ROOT, INSTANCE, encode, load_instance, reference_decode, validate_record


class GuidedAnnealingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.binary=str(Path(cls.temp.name)/'guided')
        subprocess.run(['c++','-std=c++17','-O3',str(ROOT/'ep_guided_sa.cpp'),'-o',cls.binary],check=True)
        cls.instance=load_instance(INSTANCE,m=1,gamma=0)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def call(self,instance,args,extra=''):
        return json.loads(subprocess.check_output([self.binary,*map(str,args)],input=encode(instance)+extra,text=True))
    def test_binding_masks_use_actual_active_predecessors(self):
        rng=random.Random(13);dims=[self.instance['items'][i] for i in sorted(self.instance['items'])]
        for _ in range(30):
            genome=[rng.sample(range(60),60) for _ in range(3)]
            result=self.call(self.instance,['decode',1],'\n'.join(' '.join(map(str,s)) for s in genome)+'\n')
            pos=reference_decode(self.instance,genome)
            self.assertEqual(result['positions'],pos)
            ranks=[{i:r for r,i in enumerate(s)} for s in genome]
            active=[]
            for i in genome[1]:
                expected=[0,0,0]
                for j in active:
                    a,c=ranks[0][j]<ranks[0][i],ranks[2][j]<ranks[2][i]
                    axis=0 if a and not c else 1 if c and not a else 2
                    if pos[j][axis]+dims[j][axis]==pos[i][axis]:expected[axis]|=1<<j
                self.assertEqual(result['binding'][i],expected)
                active=[j for j in active if not (pos[j][0]+dims[j][0]<=pos[i][0]+dims[i][0] and pos[j][1]+dims[j][1]<=pos[i][1]+dims[i][1] and pos[j][2]+dims[j][2]<pos[i][2]+dims[i][2])]+[i]
    def test_tied_paths_and_shading(self):
        genome=[[0,1,2],[0,1,2],[2,0,1]]
        data=dict(m=1,gamma=0,vehicles={1:(1,5,5)},items={1:(1,2,1),2:(1,1,2),3:(1,1,1)},revenues={1:1,2:1,3:10})
        extra='\n'.join(' '.join(map(str,s)) for s in genome)+'\n'
        result=self.call(data,['decode',1],extra)
        self.assertEqual(result['binding'][2][0],3)
        data['items'][1]=(1,1,1)
        result=self.call(data,['decode',1],extra)
        self.assertEqual(result['binding'][2][0],2)
    def test_annealing_accepts_losses_and_preserves_pair_initialization(self):
        initials=[]
        for probability in [0,0.8]:
            args=['search',30,2,55,7,1,20000,probability,0.02,0.0001]
            a=self.call(self.instance,args);b=self.call(self.instance,args)
            validate_record(self.instance,a,True)
            self.assertEqual(a['genome'],b['genome'])
            self.assertGreater(a['accepted_worse'],0)
            self.assertEqual(sum(x[0] for x in a['acceptance_bins']),a['steps'])
            self.assertEqual(sum(x[2] for x in a['acceptance_bins']),a['accepted_worse'])
            self.assertEqual(a['guidance_probability'],probability)
            self.assertEqual(a['guided_moves']>0,probability>0)
            initials.append(a['initial_objective'])
        self.assertEqual(*initials)


if __name__=='__main__':unittest.main()
