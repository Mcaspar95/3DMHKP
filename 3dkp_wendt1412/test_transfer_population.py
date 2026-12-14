"""Exact shared-policy CPU/GPU parity and independent packing-state audits."""
from itertools import combinations
from pathlib import Path
import unittest
from direct_graph_sa import decode
from instance_io import load_instance
from transfer_population import initial_population,NativePopulation,MLXPopulation,annealing_schedule


def audit_state(initial,state):
    n=initial['n'];dims=dict(enumerate(initial['dims']));profits=initial['profits'];cap=initial['cap']
    for b in range(initial['chains']):
        meta=state['meta'][b]
        assert meta[8]==0,('guided/transfer cycle invariant',b,meta)
        assert meta[2]>=initial['meta'][b][2] and meta[2]>=meta[1]
        for gkey,pkey,score_index in (('adj','pos',1),('best_adj','best_pos',2)):
            graph=state[gkey][b];pos=state[pkey][b];edges=[]
            assert all(graph[i][i]==0 for i in range(n))
            for i,j in combinations(range(n),2):
                assert (graph[i][j]!=0) != (graph[j][i]!=0)
                u,v=(i,j) if graph[i][j] else (j,i)
                a=graph[u][v]-1;assert a in (0,1,2);edges.append((u,v,a))
            expected=decode(n,dims,edges)
            assert expected==pos,('coordinates',b,gkey)
            assert sum(profits[i] for i in range(n) if all(pos[i][a]+dims[i][a]<=cap[a] for a in range(3)))==meta[score_index]


class PopulationTests(unittest.TestCase):
    def test_cpu_gpu_match_every_block(self):
        for name,chains in [('ep3-20-C-C-50',5),('ep3-60-U-R-90',8)]:
            data=load_instance(Path('instances/Pisinger_Egeblad_09')/(name+'.json'),m=1,gamma=0)
            initial=initial_population(data,chains,seed=17)
            cpu=NativePopulation(initial,workers=2);gpu=MLXPopulation(initial)
            try:
                for block in range(12):
                    temperature=max(1,int(sum(initial['profits'])*.05*(.002**(block/12))*1024))
                    cpu.advance(8,temperature);gpu.advance(8,temperature)
                    a,b=cpu.snapshot(),gpu.snapshot()
                    self.assertEqual(a['meta'],b['meta'],(name,block))
                    for key in ('adj','pos','best_adj','best_pos'):self.assertEqual(a[key],b[key],(name,block,key))
                    self.assertEqual(cpu.summary(),gpu.summary())
                    audit_state(initial,b)
            finally:cpu.close();gpu.close()

    def test_device_schedule_and_async_chunks(self):
        data=load_instance(Path('instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json'),m=1,gamma=0)
        initial=initial_population(data,5,seed=41)
        schedule=annealing_schedule(sum(initial['profits']),10)
        cpu=NativePopulation(initial,2);gpu=MLXPopulation(initial)
        gpu.set_schedule(schedule)
        try:
            for step in range(24):cpu.advance(1,schedule[min(step,10)])
            for _ in range(3):gpu.advance(8,1,synchronize=False)
            gpu.synchronize()
            self.assertEqual(cpu.snapshot(),gpu.snapshot())
            audit_state(initial,gpu.snapshot())
        finally:cpu.close();gpu.close()

    def test_large_container_rejected(self):
        data=dict(m=1,gamma=0,items={1:(1,1,1)},revenues={1:7},vehicles={1:(2**32,2,2)})
        with self.assertRaises(ValueError):initial_population(data,1)

    def test_full_population_parity(self):
        data=load_instance(Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'),m=1,gamma=0)
        initial=initial_population(data,512,seed=23)
        cpu=NativePopulation(initial,4);gpu=MLXPopulation(initial)
        try:
            for temperature in (10000000,1000000,100000):
                cpu.advance(8,temperature);gpu.advance(8,temperature)
                self.assertEqual(cpu.snapshot(),gpu.snapshot())
            audit_state(initial,gpu.snapshot())
        finally:cpu.close();gpu.close()

    def test_single_box_and_chunk_equivalence(self):
        data=dict(m=1,gamma=0,items={1:(1,1,1)},revenues={1:7},vehicles={1:(2,2,2)})
        initial=initial_population(data,3)
        cpu=NativePopulation(initial,1);gpu=MLXPopulation(initial)
        try:
            cpu.advance(16,1000);gpu.advance(8,1000);gpu.advance(8,1000)
            self.assertEqual(cpu.snapshot(),gpu.snapshot());audit_state(initial,gpu.snapshot())
        finally:cpu.close()


if __name__=='__main__':unittest.main()
