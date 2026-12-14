import copy
import unittest
from unittest.mock import patch
from metaheuristics import Candidate, Decoder, Placement, Solution, _recover_feasible_packing, simulated_annealing, validate_solution

class RecoveryTests(unittest.TestCase):
    def test_conflict_loss_and_unchanged_geometry(self):
        # Central box earns 10; its two disjoint neighbors together earn 12.
        boxes = [Placement(1,(1,0,0),(2,1,1)), Placement(2,(0,0,0),(2,1,1)),
                 Placement(3,(2,0,0),(2,1,1)), Placement(4,(-1,0,0),(1,1,1))]
        instance = dict(m=1,items={b.customer:b.dims for b in boxes},
                        revenues={1:10,2:6,3:6,4:100},vehicles={1:(4,2,2)},gamma=0,costs={})
        raw = Solution(-100,122,0,{1:[0,1,2,3,4,0]},{1:boxes},[1,2,3,4],(1,1,1,1),(0,1,2,3),is_feasible=False)
        original = copy.deepcopy(raw)
        recovered = _recover_feasible_packing(instance,raw)
        validate_solution(instance,recovered)
        self.assertEqual(recovered.served,[2,3])
        self.assertEqual(recovered.objective,12)
        self.assertEqual(recovered.packing[1],[boxes[1],boxes[2]])
        self.assertEqual(recovered.assignment,(0,1,1,0))
        self.assertTrue(recovered.archive_recovered)
        self.assertEqual(raw,original)
        instance.update(weights={2:3,3:2},weight_capacity=3)
        recovered = _recover_feasible_packing(instance,raw)
        validate_solution(instance,recovered)
        self.assertEqual(recovered.served,[3])

    def test_initial_overlap_recovers_nonempty_without_changing_population(self):
        instance=dict(m=1,items={1:(2,2,2),2:(2,2,2)},revenues={1:10,2:15},vehicles={1:(2,2,2)},gamma=0,costs={})
        frames=[]
        result=simulated_annealing(instance,iterations=0,population_size=2,
            absolute_backend='native',capture_population=True,progress_callback=frames.append)
        validate_solution(instance,result)
        self.assertEqual(result.served,[2])
        self.assertTrue(result.archive_recovered)
        self.assertEqual(result.overlap_box_count,0)
        self.assertEqual(result.recovery_source_overlap,(2,2,8))
        self.assertEqual(frames[0].overlap_box_count,2)
        self.assertTrue(all(len(s.served)==2 for s in frames[0].population_members))

    def test_overlap_count_is_distinct_boxes_not_pairs_or_boundary(self):
        instance=dict(m=1,items={i:(2,2,2) for i in range(1,6)},
                      revenues={i:10 for i in range(1,6)},vehicles={1:(6,6,6)},gamma=0,costs={})
        boxes=[Placement(i,(0,0,0),(2,2,2)) for i in range(1,4)]
        boxes += [Placement(4,(2,0,0),(2,2,2)), Placement(5,(-3,0,0),(2,2,2))]
        decoder=Decoder(instance,absolute_backend='native',penalize_overlaps=True)
        result=decoder._finish_decode(Candidate((1,)*5,tuple(range(5))),{1:[]},{1:boxes})
        self.assertEqual(result.overlap_box_count,3)
        self.assertEqual(result.overlap_violation,24)
        self.assertGreater(result.boundary_violation,0)

    def test_recovery_runs_each_block(self):
        instance=dict(m=1,items={1:(2,2,2),2:(2,2,2)},revenues={1:10,2:15},vehicles={1:(2,2,2)},gamma=0,costs={})
        with patch('metaheuristics._recover_feasible_packing', wraps=_recover_feasible_packing) as recover:
            result=simulated_annealing(instance,iterations=6,population_size=2,
                cooperative_interval=2,parallel_workers=1,absolute_backend='native',seed=4)
        self.assertEqual(recover.call_count,4)  # Initialization plus three blocks.
        validate_solution(instance,result)
        self.assertEqual(result.objective,15)

if __name__=='__main__': unittest.main()
