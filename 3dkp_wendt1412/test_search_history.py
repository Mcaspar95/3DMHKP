"""Logging must preserve fixed-transition search trajectories."""
from pathlib import Path
import unittest
from instance_io import load_instance
from critical_triple_sa import critical_triple_sa
from direct_graph_sa import direct_graph_sa


class SearchHistoryTests(unittest.TestCase):
    def test_history_does_not_change_search(self):
        data = load_instance(Path('instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json'), m=1, gamma=0)
        for solver, extra in [(critical_triple_sa, {}), (direct_graph_sa, {}),
                              (direct_graph_sa, dict(axis_transfer_probability=.5))]:
            kwargs = dict(seed=4, seconds=None, iterations=1000, guided_probability=.8, **extra)
            a, sa = solver(data, **kwargs)
            events = []
            b, sb = solver(data, collect_history=True, progress_callback=events.append, **kwargs)
            self.assertEqual(a.objective, b.objective)
            for key in ('steps', 'accepted', 'guided_moves', 'genome' if solver is critical_triple_sa else 'edges'):
                self.assertEqual(sa[key], sb[key])
            self.assertEqual(sb['history'], events)
            self.assertEqual(events[0]['step'], 0)
            self.assertEqual(events[0]['objective'], sb['initial_objective'])
            self.assertEqual(events[-1]['objective'], b.objective)
            self.assertLessEqual(events[-1]['seconds'], sb['seconds'])
            for u, v in zip(events, events[1:]):
                self.assertLess(u['step'], v['step'])
                self.assertLess(u['objective'], v['objective'])
                self.assertLessEqual(u['seconds'], v['seconds'])


if __name__ == '__main__':
    unittest.main()
