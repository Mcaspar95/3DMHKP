"""Exact native/Python trajectories, including random state and best archives."""
import random
import unittest
from pathlib import Path
from instance_io import load_instance
from transfer_population import initial_population,annealing_schedule
from triple_population import _TripleShard,NativeTriplePopulation
from benchmark_long_population_pair import audit_triples

class NativeTripleTests(unittest.TestCase):
    def check_case(self,data,chains=3,seed=17,blocks=12):
        initial=initial_population(data,chains,seed);reference=_TripleShard(data,initial,0,chains)
        native=NativeTriplePopulation(data,initial,2);schedule=annealing_schedule(sum(initial['profits']),60)
        reference.schedule=schedule;native.set_schedule(schedule)
        try:
            for block in range(blocks):
                reference.advance(8);native.advance(8);state=native.snapshot()
                for a,b in zip(reference.states,state):
                    self.assertEqual(a['rng'].getstate(),b['rng'].getstate(),('rng',len(data['items']),block))
                    self.assertEqual({k:v for k,v in a.items() if k!='rng'},{k:v for k,v in b.items() if k!='rng'},('state',len(data['items']),block))
            audit_triples(initial,state)
        finally:native.close()
    def test_instances(self):
        for name in ('ep3-20-C-C-50','ep3-60-U-R-90'):
            self.check_case(load_instance(Path('instances/Pisinger_Egeblad_09')/(name+'.json'),m=1,gamma=0))
    def test_sizes_and_sampling_boundaries(self):
        for n in (1,2,21,22,65,128):
            rng=random.Random(n)
            data=dict(m=1,gamma=0,items={i:tuple(rng.randint(1,8) for _ in range(3)) for i in range(1,n+1)},revenues={i:rng.randint(0,20) for i in range(1,n+1)},vehicles={1:(10,12,14)})
            self.check_case(data,chains=2,seed=n,blocks=5)
    def test_chunk_and_worker_equivalence(self):
        data=load_instance(Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'),m=1,gamma=0)
        initial=initial_population(data,8,5);a=NativeTriplePopulation(data,initial,1);b=NativeTriplePopulation(data,initial,4)
        schedule=annealing_schedule(sum(initial['profits']),50)
        try:
            for p in (a,b):p.set_schedule(schedule)
            a.advance(96)
            for _ in range(12):b.advance(8)
            for x,y in zip(a.snapshot(),b.snapshot()):
                self.assertEqual(x.pop('rng').getstate(),y.pop('rng').getstate());self.assertEqual(x,y)
            audit_triples(initial,a.snapshot())
        finally:a.close();b.close()

if __name__=='__main__':unittest.main()
