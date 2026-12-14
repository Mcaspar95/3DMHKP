import copy
import random
import unittest
import mlx.core as mx
from continuous_3dkp import continuous_loss, extract_solution, solve, explore_state, continuous_sa_step
from metaheuristics import validate_solution


def instance():
    return {'m': 1, 'n': 2, 'gamma': 0, 'vehicles': {1: (3., 1., 1.)},
            'items': {2: (1., 1., 1.), 7: (1., 1., 1.)},
            'revenues': {2: 3., 7: 5.}, 'costs': {}}


class ContinuousTests(unittest.TestCase):
    def test_gradient_finite_difference(self):
        state = mx.array([[[.1, .1, .1, .7], [.3, .2, .15, .6]]])
        d = mx.array([[.4, .5, .6], [.3, .4, .5]])
        args = (d, mx.array([1., .8]), mx.array([True, True]), mx.array(.02), mx.array(.1))
        g = mx.grad(continuous_loss)(state, *args).tolist()
        for box in range(2):
            for axis in range(4):
                delta = mx.zeros_like(state)
                delta[0, box, axis] = .001
                fd = ((continuous_loss(state+delta, *args)-continuous_loss(state-delta, *args))/.002).item()
                self.assertAlmostEqual(g[0][box][axis], fd, delta=.005)

    def test_extraction_and_exact_contacts(self):
        data = instance()
        result = extract_solution(data, [[[0, 0, 0], [1, 0, 0]]], [[1, 1]])
        self.assertEqual(result.objective, 8.)
        overlap = [[[0, 0, 0], [.5, 0, 0]]]
        self.assertEqual(extract_solution(data, overlap, [[1, 1]]).objective, 5.)
        self.assertEqual(extract_solution(data, overlap, [[1, 1]], repair=False).objective, 0.)
        self.assertEqual(extract_solution(data, overlap, [[.49, .49]]).objective, 0.)

    def test_solvers_fixed_dimensions_and_shared_initialization(self):
        data = instance()
        original = copy.deepcopy(data)
        starts = []
        for method in ('continuous', 'continuous_explore', 'continuous_sa', 'binary_sa', 'binary_force'):
            result, stats = solve(data, method=method, seconds=30, max_steps=20, population=3, seed=9)
            validate_solution(data, result)
            self.assertGreater(result.objective, 0)
            self.assertEqual(stats['steps'], 20)
            starts.append(stats['initial_profit'])
            for p in result.packing[1]:
                self.assertEqual(p.dims, data['items'][p.customer])
        self.assertEqual(len(set(starts)), 1)
        self.assertEqual(data, original)

    def test_impossible_and_unprofitable_boxes(self):
        data = instance()
        # This box fits only after rotation; fixed orientations must reject it.
        data['items'][2] = (1., 2., 1.)
        data['revenues'][7] = -1.
        for method in ('continuous', 'binary_sa', 'binary_force'):
            result, stats = solve(data, method=method, max_steps=1, seconds=10)
            self.assertEqual(result.objective, 0)
            self.assertEqual(result.assignment, (0, 0))
            self.assertEqual(stats['steps'], 0)

    def test_scope(self):
        for change in ({'m': 2}, {'gamma': 1}, {'weight_capacity': 10}):
            with self.assertRaises(ValueError):
                solve({**instance(), **change})

    def test_exploration_resets_only_selected_adam_state(self):
        state = mx.array([[[.1, .2, .3, 0.], [.2, .3, .4, 1.]],
                          [[.3, .2, .1, .4], [.1, .1, .1, .6]]])
        moments = mx.ones_like(state)
        ages = mx.ones((2, 2, 1))*17
        dims = mx.array([[.2, .3, .4], [.4, .5, .6]])
        args = (state, moments, moments, ages, dims)
        flags = ([False, True], [[True, False], [False, False]])
        out = explore_state(*args, random.Random(9), *flags)
        repeat = explore_state(*args, random.Random(9), *flags)
        self.assertEqual(out[0].tolist(), repeat[0].tolist())
        self.assertEqual(out[0][0, 1].tolist(), state[0, 1].tolist())
        self.assertEqual(out[1][0, 1].tolist(), [1.]*4)
        self.assertEqual(out[3][0, 1].item(), 17)
        self.assertAlmostEqual(out[0][0, 0, 3].item(), .1)
        for chain, box in [(0, 0), (1, 0), (1, 1)]:
            self.assertEqual(out[1][chain, box].tolist(), [0.]*4)
            self.assertEqual(out[2][chain, box].tolist(), [0.]*4)
            self.assertEqual(out[3][chain, box].item(), 0)
            for axis in range(3):
                self.assertGreaterEqual(out[0][chain, box, axis].item(), 0)
                self.assertLessEqual(out[0][chain, box, axis].item(), 1-dims[box, axis].item()+1e-7)

    def test_restart_integration_preserves_archive(self):
        result, stats = solve(instance(), method='continuous_explore', seconds=30,
                              max_steps=40, population=3, seed=9,
                              restart_after=.0001, reinsert_every=.0001)
        self.assertGreater(stats['restarted_chains'], 0)
        self.assertGreaterEqual(result.objective, stats['initial_profit'])
        self.assertTrue(all(a['profit'] <= b['profit'] for a, b in zip(stats['history'], stats['history'][1:])))
        validate_solution(instance(), result)

    def test_continuous_sa_acceptance_and_reflection(self):
        state = mx.array([[[.1, 0., 0., .5], [.7, 0., 0., .5]]])
        dims = mx.array([[.2, 1., 1.], [.2, 1., 1.]])
        args = (dims, mx.array([1., 1.]), mx.array([True, True]),
                mx.array(.001), mx.array(0.), mx.array(0.), mx.array([0]))
        tail = (mx.zeros((1, 4)), mx.array([False]), mx.array([.5]))
        out, accept = continuous_sa_step()(state, *args, mx.array([[0., 0., 0., .2]]), *tail)
        self.assertTrue(accept.item())
        self.assertAlmostEqual(out[0, 0, 3].item(), .7, places=5)
        self.assertEqual(out[0, 1].tolist(), state[0, 1].tolist())
        out, accept = continuous_sa_step()(state, *args, mx.array([[0., 0., 0., -.2]]), *tail)
        self.assertFalse(accept.item())
        self.assertEqual(out.tolist(), state.tolist())
        # Large reflected moves stay in the domain, including fixed-width axes.
        hot = (*args[:5], mx.array(1e6), args[6])
        out, _ = continuous_sa_step()(state, *hot, mx.array([[7., 3., -4., 9.]]), *tail)
        self.assertGreaterEqual(out[0, 0, 0].item(), 0)
        self.assertLessEqual(out[0, 0, 0].item(), .800001)
        self.assertEqual(out[0, 0, 1:3].tolist(), [0., 0.])
        self.assertTrue(0 <= out[0, 0, 3].item() <= 1)

    def test_hybrid_handoff_and_budget(self):
        result, stats = solve(instance(), method='adam_sa', seconds=.3, population=3,
                              warm_start_seconds=.1, block_size=1, seed=9)
        self.assertIsNotNone(stats['phase_change'])
        self.assertGreater(stats['phase_change']['adam_steps'], 0)
        self.assertGreater(stats['steps'], stats['phase_change']['adam_steps'])
        self.assertGreaterEqual(result.objective, stats['phase_change']['feasible_profit'])
        validate_solution(instance(), result)
        with self.assertRaises(ValueError):
            solve(instance(), method='adam_sa', seconds=10, warm_start_seconds=15)


if __name__ == '__main__':
    unittest.main()
