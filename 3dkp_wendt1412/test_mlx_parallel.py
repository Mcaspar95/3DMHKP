"""Cooperative proposal variants must exactly preserve the native trajectory."""
import unittest
import random
from pathlib import Path
from instance_io import load_instance
from transfer_population import NativePopulation,MLXPopulation,initial_population,annealing_schedule
from test_transfer_population import audit_state

class ParallelTests(unittest.TestCase):
    def test_stages(self):
        for name,chains in [('ep3-20-C-C-50',5),('ep3-60-U-R-90',8)]:
            data=load_instance(Path('instances/Pisinger_Egeblad_09')/(name+'.json'),m=1,gamma=0)
            initial=initial_population(data,chains,23);schedule=annealing_schedule(sum(initial['profits']),80)
            cpu=NativePopulation(initial,2);gpu=[MLXPopulation(initial,stage=s) for s in range(5)]
            try:
                for p in [cpu,*gpu]:p.set_schedule(schedule)
                for block in range(12):
                    cpu.advance(8);ref=cpu.snapshot()
                    for stage,p in enumerate(gpu):
                        p.advance(8);self.assertEqual(p.snapshot(),ref,(name,stage,block))
                audit_state(initial,ref)
            finally:
                for p in [cpu,*gpu]:p.close()
    def test_bitset_boundaries(self):
        for n in (33,65,128):
            rng=random.Random(n)
            data=dict(m=1,gamma=0,items={i:tuple(rng.randint(1,6) for _ in range(3)) for i in range(1,n+1)},revenues={i:rng.randint(1,30) for i in range(1,n+1)},vehicles={1:(15,17,19)})
            initial=initial_population(data,2,seed=n);cpu=NativePopulation(initial,1)
            cpu.advance(16,10000)
            try:
                for stage in range(1,5):
                    p=MLXPopulation(initial,stage);p.advance(16,10000)
                    self.assertEqual(cpu.snapshot(),p.snapshot(),(n,stage));p.close()
                audit_state(initial,cpu.snapshot())
            finally:cpu.close()

    def test_singleton(self):
        initial=initial_population(dict(m=1,gamma=0,items={1:(1,1,1)},revenues={1:7},vehicles={1:(2,2,2)}),3)
        cpu=NativePopulation(initial,1);cpu.advance(8)
        try:
            for stage in range(5):
                p=MLXPopulation(initial,stage);p.advance(8);self.assertEqual(p.snapshot(),cpu.snapshot());p.close()
        finally:cpu.close()

if __name__=='__main__':unittest.main()
