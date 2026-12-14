import unittest
from adaptive_anchor_temperature import PopulationDeclineCooling
from anchor_sa import anchor_repair_simulated_annealing
import test_metaheuristics as fixtures

class AdaptiveTests(unittest.TestCase):
    def test_decline_and_reset(self):
        c=PopulationDeclineCooling(window=2);t=100
        for i,x in enumerate([10,10,9,9,8,8,7,7],1): t=c(i,x,t)
        self.assertEqual(t,80)
        self.assertEqual(len(c.windows),4)
        for i,x in enumerate([6,6,5,5,4,4],9):t=c(i,x,t)
        self.assertEqual(t,80)  # fresh baseline, only two new declines
        for i in [15,16]:t=c(i,3,t)
        self.assertEqual(t,64)
    def test_flat_or_increasing_does_not_cool(self):
        c=PopulationDeclineCooling(window=1)
        for i,x in enumerate([10,9,8,8,7,6,7,6,5]):
            self.assertEqual(c(i,x,100),100)
    def test_solver_observes_live_mean_every_sweep(self):
        calls=[];frames=[]
        def control(step,avg,t):
            calls.append((step,avg,t));return t*.5
        instance=fixtures.MetaheuristicTests.two_item_instance(container=(3,3,3))
        anchor_repair_simulated_annealing(instance,iterations=5,population_size=4,seed=1,
            initial_temperature=100,cooling_rate=1,population_temperature_control=control,
            capture_population=True,progress_interval=1,progress_callback=frames.append)
        self.assertEqual([c[0] for c in calls],list(range(1,6)))
        for c,f in zip(calls,frames[1:]):
            self.assertEqual(c[1],sum(s.objective for s in f.population_members)/4)
            self.assertEqual(f.temperature,c[2]*.5)

if __name__=='__main__':unittest.main()
