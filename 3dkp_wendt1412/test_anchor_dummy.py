import copy
from pathlib import Path
import unittest
from anchor_sa import anchor_repair_simulated_annealing
from instance_io import load_instance
from metaheuristics import validate_solution

class AnchorDummyTests(unittest.TestCase):
    def test_disabling_dummy_preserves_real_assignments(self):
        for trucks in [1, 2]:
            instance = load_instance(Path(__file__).with_name('instances')/'BL9.json')
            instance['m'] = trucks
            for truck in range(2, trucks + 1):
                instance['vehicles'][truck] = instance['vehicles'][1]
            snapshots=[]
            result=anchor_repair_simulated_annealing(
                instance, iterations=30, population_size=4, seed=5,
                cooperative_interval=1, progress_interval=1, cotrans_probability=1,
                capture_population=True, allow_unassigned=False,
                progress_callback=snapshots.append)
            for snapshot in [*snapshots,result]:
                for solution in [snapshot,*snapshot.population_members]:
                    self.assertTrue(all(1 <= v <= trucks for v in solution.assignment))
                    validate_solution(instance, solution)

    def test_default_retains_dummy_behavior(self):
        instance=load_instance(Path(__file__).with_name('instances')/'BL9.json')
        kwargs=dict(iterations=30,population_size=4,seed=5,initial_temperature=1e10,
                    capture_population=True,cooperative_interval=1,progress_interval=1)
        snapshots=[]
        default=anchor_repair_simulated_annealing(instance,progress_callback=snapshots.append,**kwargs)
        explicit=anchor_repair_simulated_annealing(instance,allow_unassigned=True,**kwargs)
        self.assertEqual(default,explicit)
        self.assertTrue(any(0 in member.assignment for snap in snapshots for member in snap.population_members))

if __name__=='__main__':
    unittest.main()
