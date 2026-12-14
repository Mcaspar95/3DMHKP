import unittest
from anchor_sa import anchor_repair_simulated_annealing
import test_metaheuristics as fixtures
from benchmark_anchor_factor_cooperation import CONFIGS

class CooperationMetricsTests(unittest.TestCase):
    def test_single_chain_without_cooperation(self):
        metrics=[]
        result=anchor_repair_simulated_annealing(fixtures.MetaheuristicTests.two_item_instance(),
            iterations=50,population_size=1,seed=1,cotrans_probability=0,
            diagnostics_observer=metrics.append,capture_population=True)
        self.assertEqual(result.search_steps,50)
        self.assertEqual(len(result.population_members),1)
        self.assertEqual(metrics[-1]['moves']['local']['attempts'],50)
        self.assertTrue(all(v == 0 for v in metrics[-1]['moves']['cooperation'].values()))
        with self.assertRaisesRegex(ValueError,'requires zero cooperation'):
            anchor_repair_simulated_annealing(fixtures.MetaheuristicTests.two_item_instance(),
                population_size=1,cotrans_probability=.3)

    def test_observer_preserves_search(self):
        instance=fixtures.MetaheuristicTests.two_item_instance(container=(3,3,3))
        options=dict(iterations=50,population_size=4,seed=7,cotrans_probability=.3)
        plain=anchor_repair_simulated_annealing(instance,**options)
        metrics=[]
        instrumented=anchor_repair_simulated_annealing(instance,diagnostics_observer=metrics.append,**options)
        self.assertEqual(plain,instrumented)
        self.assertEqual(metrics[-1]['moves']['local']['attempts'],200)
        for st in metrics[-1]['moves'].values():
            self.assertLessEqual(st['accepted_changed'],st['attempts']-st['unchanged'])
            self.assertLessEqual(st['archive_improvements'],st['recipient_improvements'])
        self.assertLessEqual(metrics[-1]['packing_unique'],4)
    def test_zero_and_full_cooperation(self):
        for rate,expected in [(0,0),(1,40)]:
            metrics=[]
            anchor_repair_simulated_annealing(fixtures.MetaheuristicTests.two_item_instance(),
                iterations=10,population_size=4,seed=1,cotrans_probability=rate,diagnostics_observer=metrics.append)
            self.assertEqual(metrics[-1]['moves']['cooperation']['attempts'],expected)
    def test_grid_excludes_saved_baseline(self):
        self.assertEqual(set(CONFIGS.values()),{(.8,0),(.8,.3),(.95,0),(.95,.1),(.95,.3)})
if __name__=='__main__':unittest.main()
