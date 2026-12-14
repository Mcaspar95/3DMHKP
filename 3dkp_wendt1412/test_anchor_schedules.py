import unittest
from benchmark_anchor_schedules import schedule_temperature
from anchor_sa import anchor_repair_simulated_annealing
from test_metaheuristics import MetaheuristicTests
from metaheuristics import validate_solution

class AnchorSchedulesTests(unittest.TestCase):
    def test_geometric_endpoints_and_midpoint(self):
        self.assertEqual(schedule_temperature('hour_geometric',0,3600,1000),1000)
        self.assertAlmostEqual(schedule_temperature('hour_geometric',1800,3600,1000),1000*.001**.5)
        self.assertAlmostEqual(schedule_temperature('hour_geometric',3600,3600,1000),1)
    def test_reheat_boundaries(self):
        self.assertAlmostEqual(schedule_temperature('reheat4',899.999,3600,1000),1,places=4)
        for t in (900,1800,2700):self.assertEqual(schedule_temperature('reheat4',t,3600,1000),1000)
        self.assertAlmostEqual(schedule_temperature('reheat4',3600,3600,1000),1)
    def test_checkpoint_archive(self):
        instance=MetaheuristicTests.two_item_instance(container=(3,3,3))
        frames=[]
        result=anchor_repair_simulated_annealing(instance,iterations=30,population_size=4,seed=1,progress_interval=1,progress_callback=frames.append)
        archives=[f.best_feasible_solution for f in frames]
        for a in archives:validate_solution(instance,a)
        values=[a.objective for a in archives]
        self.assertEqual(values,sorted(values))
        self.assertEqual(result.objective,values[-1])
        self.assertTrue(all(a.objective>=f.objective for a,f in zip(archives,frames)))

if __name__=='__main__':unittest.main()
