"""Differential checks against the retained Python geometry/search paths."""
import copy
import math
import os
import random
import time
import unittest
from unittest.mock import patch

import metaheuristics as mh
import native_heuristics as nh
import persistent_search as ps
import vlsi_sa as vs
from anchor_sa import anchor_repair_simulated_annealing
from test_vlsi_sa import instance


@unittest.skipIf(nh.BACKEND is None, 'C compiler unavailable')
class NativeHeuristicTests(unittest.TestCase):
    def test_fill_compaction_and_refill_match_random_reference(self):
        rng=random.Random(812)
        for case in range(50):
            n=rng.randrange(1,30);m=1+case%2
            data=instance({i:tuple(rng.randint(1,5) for _ in range(3)) for i in range(1,n+1)},
                {i:rng.randint(1,50) for i in range(1,n+1)},container=(9,8,7),trucks=m,
                weights={i:rng.random()*4 for i in range(1,n+1)},capacity=10.5 if case%3==0 else None)
            data['allow_rotations']=bool(case%2)
            fast=vs.FloorplanDecoder(data);order=list(range(n));rng.shuffle(order)
            state=vs.Floorplan(tuple(rng.randint(0,m) for _ in order),tuple(order),
                tuple(rng.randrange(len(c)) for c in fast.choices),tuple(rng.choice(vs.AXES) for _ in range(m)))
            got=fast.decode(state)
            with patch.object(vs,'_FAST_GEOMETRY',None):expected=vs.FloorplanDecoder(data).decode(state)
            self.assertEqual(got,expected,case);mh.validate_solution(data,got)

    def test_overlap_all_penalties_float_coordinates_and_multi_vehicle(self):
        rng=random.Random(991)
        for case in range(60):
            data=instance({i:(2,3,4) for i in range(1,16)},{i:rng.random()*50 for i in range(1,16)},trucks=2,container=(9,8,7))
            decoder=mh.Decoder(data,penalize_overlaps=True,absolute_backend='native',penalty_mode=('volume','profit')[case%2],clip_bounds=False,boundary_strength=1.2)
            c=mh.Candidate((1,)*15,tuple(range(15)))
            packing={v:[mh.Placement(i,tuple(rng.uniform(-2,8) for _ in range(3)),(2,3,4)) for i in range(v,16,2)] for v in (1,2)}
            with patch.object(mh,'_FAST_GEOMETRY',None):expected=decoder._finish_decode(c,{1:[0],2:[0]},copy.deepcopy(packing))
            got=decoder._finish_decode(c,{1:[0],2:[0]},packing)
            self.assertEqual(got,expected,case)

    def test_persistent_insertion_matches_reference(self):
        rng=random.Random(231)
        data=instance({i:(1+i%3,1+i%4,1+i%2) for i in range(1,16)},{i:i for i in range(1,16)},container=(9,8,7))
        engine=ps.PersistentSearch(data,seed=1)
        for case in range(40):
            state=vs.Floorplan((1,)*15,tuple(rng.sample(range(15),15)),(0,)*15,(rng.choice(vs.AXES),))
            packing=vs.FloorplanDecoder(data).decode(state).packing[1]
            packing=[p for p in packing if p.customer!=1]
            with patch.object(ps,'_FAST_GEOMETRY',None):expected=engine._insert(1,1,packing,time.monotonic()+10)
            got=engine._insert(1,1,packing,time.monotonic()+10)
            self.assertEqual(got,expected,case)

    def test_triples_match_native_reference_including_negative_orientation(self):
        rng=random.Random(39)
        data=instance({i:(1+i%3,1+i%4,1+i%2) for i in range(1,31)},{i:i for i in range(1,31)},container=(9,8,7))
        decoder=mh.Decoder(data)
        for case in range(60):
            genome=tuple(tuple(rng.sample(range(30),30)) for _ in range(3))+(tuple(rng.randrange(-100,100) for _ in range(30)),)
            customers=rng.sample(list(data['items']),rng.randrange(31))
            got=decoder._sequence_triple_state(customers,(9,8,7),genome)
            with patch.object(decoder,'_prepared_triples',None):expected=decoder._sequence_triple_state(customers,(9,8,7),genome)
            self.assertEqual(got,expected,case)
        with self.assertRaises(ValueError):
            decoder._prepared_triples.decode(((0,)*30,)*4,[True]*30)

    def test_native_anchor_matches_every_checkpoint_and_temperature_control(self):
        for n in (1,2,8,21,22,60):
            for rotate in (False,True):
                data=instance({i:(1+i%3,1+i%4,1+i%2) for i in range(1,n+1)},
                              {i:i*11 for i in range(1,n+1)},container=(9,8,7))
                data['allow_rotations']=rotate
                def run(reference):
                    snapshots=[];calls=[0]
                    def control():
                        calls[0]+=1
                        return 20. if calls[0]==75 else None
                    with patch.dict(os.environ,{'PACKING_PYTHON_REFERENCE':'1' if reference else '0'}):
                        result=anchor_repair_simulated_annealing(data,iterations=250,seed=4294967303,
                            population_size=1,cotrans_probability=0,progress_interval=10,capture_population=True,
                            temperature_control=control,progress_callback=snapshots.append)
                    return result,snapshots,calls
                self.assertEqual(run(False),run(True),(n,rotate))

    def test_anchor_fallback_and_stop(self):
        import native_anchor
        data=instance({1:(1,2,3),2:(2,1,3)},{1:4,2:6},container=(5,5,5))
        # Multi-chain remains the general implementation.
        with patch.object(native_anchor,'backend',side_effect=AssertionError('unexpected dispatch')):
            mh.validate_solution(data,anchor_repair_simulated_annealing(data,iterations=10,population_size=2,seed=1))
        calls=[0]
        def stop():calls[0]+=1;return calls[0]>13
        result=anchor_repair_simulated_annealing(data,iterations=1000,population_size=1,cotrans_probability=0,seed=1,stop_callback=stop)
        self.assertEqual(result.search_steps,13)

    def test_gui_publication_stays_bounded_without_render_ack(self):
        import queue
        from gui_progress import SnapshotPublisher
        events=queue.Queue();clock=[0.]
        publish=SnapshotPublisher(events,clock=lambda:clock[0])
        publish('initial')
        # A stalled renderer must never block the worker or accumulate frames.
        for i in range(1000):
            clock[0]+=1.;publish(i)
        self.assertEqual(events.qsize(),2)
        kind,(value,ack)=events.get_nowait()
        self.assertEqual((kind,value),('solution','initial'))
        kind,mailbox=events.get_nowait()
        self.assertEqual(kind,'latest_status');self.assertEqual(mailbox.take_status(),999)
        ack.set();clock[0]+=1;publish('next')
        self.assertEqual(events.get_nowait()[1][0],'next')

    def test_compiler_cache_reuses_identical_build_and_invalidates_inputs(self):
        import pathlib, tempfile
        import native_build
        import subprocess
        compiler=__import__('shutil').which('cc')
        with tempfile.TemporaryDirectory() as temporary:
            root=pathlib.Path(temporary);source=root/'probe.c';output=root/'probe'
            source.write_text('int main(void){return 73;}\n')
            command=[compiler,str(source),'-o',str(output)]
            first=native_build.compile_cached(command,[source],output)
            with patch.object(native_build.subprocess,'run',side_effect=AssertionError('recompiled')):
                self.assertEqual(native_build.compile_cached(command,[source],output),first)
            self.assertEqual(subprocess.run([str(first)]).returncode,73)
            source.write_text('int main(void){return 74;}\n')
            second=native_build.compile_cached(command,[source],output)
            self.assertNotEqual(first,second)
            self.assertEqual(subprocess.run([str(second)]).returncode,74)


if __name__=='__main__':unittest.main()
