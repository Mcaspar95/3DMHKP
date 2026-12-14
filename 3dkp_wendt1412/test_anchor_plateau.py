import unittest
from adaptive_anchor_temperature import PopulationPlateauCooling, RevenueStagnation
from anchor_sa import anchor_repair_simulated_annealing
import test_metaheuristics as fixtures

class PlateauTests(unittest.TestCase):
    def test_flat_declining_and_reset(self):
        c=PopulationPlateauCooling(window=1)
        t=100
        for i,x in enumerate([10,10,9,10]):t=c(i,x,t)
        self.assertEqual(t,80)
        for i,x in enumerate([8,8,8]):t=c(i,x,t)
        self.assertEqual(t,80)
        self.assertEqual(c(8,8,t),64)
    def test_record_resets_patience_but_recovery_does_not(self):
        c=PopulationPlateauCooling(window=1)
        for i,x in enumerate([10,9,8,11,10,9]):self.assertEqual(c(i,x,100),100)
        self.assertEqual(c(6,10,100),80)
    def test_gentle_factor_and_reset(self):
        c=PopulationPlateauCooling(window=2, factor=.99)
        temperature=100
        for sweep in range(1,17):
            temperature=c(sweep,10,temperature)
        self.assertAlmostEqual(temperature,98.01)
        self.assertEqual(sum(w['cooled'] for w in c.windows),2)
        self.assertEqual([w['sweep'] for w in c.windows if w['cooled']],[8,16])

    def test_timer_strict_improvement(self):
        now=[0];c=RevenueStagnation(clock=lambda:now[0]);c.observe(10)
        now[0]=299;c.observe(10);self.assertFalse(c.expired())
        now[0]=300;self.assertTrue(c.expired())
        c.observe(11);self.assertFalse(c.expired())
        now[0]=599;c.observe(9);self.assertFalse(c.expired())
        now[0]=600;self.assertTrue(c.expired())
    def test_archive_observed_each_sweep(self):
        observed=[]
        r=anchor_repair_simulated_annealing(fixtures.MetaheuristicTests.two_item_instance(container=(3,3,3)),iterations=5,population_size=4,seed=1,best_observer=lambda s:observed.append(s.revenue))
        self.assertEqual(len(observed),6)
        self.assertEqual(observed,sorted(observed));self.assertEqual(observed[-1],r.revenue)
if __name__=='__main__':unittest.main()
