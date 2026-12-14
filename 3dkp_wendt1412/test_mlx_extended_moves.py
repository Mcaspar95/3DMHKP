"""Metal tests for fixed-shape snap, swap, compaction, and scale moves."""
import unittest


class ExtendedMoveTests(unittest.TestCase):
    def test_snap_to_neighbor_and_wall(self):
        import mlx.core as mx
        from mlx_relaxation import _snap_displacement

        p = mx.array([[[1., 1., 1.], [5., 1., 1.]],
                      [[4., 2., 2.], [8., 2., 2.]]])
        d = mx.full((2, 2, 3), 2.)
        active = mx.array([[True, True], [True, False]])
        move, valid = _snap_displacement(
            p, d, active, mx.array([[10., 10., 10.]] * 2),
            mx.array([0, 0]), mx.array([0, 0]), mx.array([1, 1]),
            mx.array([False, False]), True)
        self.assertEqual(valid.tolist(), [True, True])
        self.assertEqual(move.tolist(), [[2., 0., 0.], [-4., 0., 0.]])

    def test_compaction_stops_at_projected_blocker(self):
        import mlx.core as mx
        from mlx_relaxation import _compaction_displacement

        p = mx.array([[[5., 0., 0.], [2., 0., 0.], [4., 5., 0.]]])
        d = mx.full((1, 3, 3), 2.)
        move, valid = _compaction_displacement(
            p, d, mx.array([[True, True, True]]), mx.array([0]), mx.array([0]))
        self.assertEqual(valid.tolist(), [True])
        self.assertEqual(move.tolist(), [[-1., 0., 0.]])

    def test_swap_exchanges_anchors(self):
        import mlx.core as mx
        from mlx_relaxation import _compiled_swap_transition, _penalized_energy

        p = mx.array([[[0., 0., 0.], [6., 6., 6.]]])
        d = mx.array([[[1., 1., 1.], [2., 2., 2.]]])
        profits = mx.array([[1., 1.]])
        active = mx.array([[True, True]])
        containers = mx.array([[10., 10., 10.]])
        energy = _penalized_energy(p, d, profits, active, containers, 10.)
        out = _compiled_swap_transition()(
            p, d, profits, containers, active, energy, mx.array([0]),
            mx.array([1]), mx.array([0.]), mx.array(0.), mx.array(10.))
        self.assertTrue(out[3].item())
        self.assertEqual(out[0].tolist(), [[[6., 6., 6.], [0., 0., 0.]]])

    def test_swap_atomically_replaces_active_with_inactive(self):
        import mlx.core as mx
        from mlx_relaxation import _compiled_swap_transition, _penalized_energy

        # The excluded box has higher profit and fits at the included box's
        # anchor.  The move should activate it and deactivate the donor in one
        # energy evaluation, rather than crossing a deletion/insertion barrier.
        p = mx.array([[[1., 1., 1.], [7., 7., 7.]]])
        d = mx.array([[[2., 2., 2.], [2., 2., 2.]]])
        profits = mx.array([[5., 20.]])
        active = mx.array([[True, False]])
        containers = mx.array([[6., 6., 6.]])
        energy = _penalized_energy(p, d, profits, active, containers, 10.)
        out = _compiled_swap_transition(exchange=True)(
            p, d, profits, containers, active, energy, mx.array([0]),
            mx.array([1]), mx.array([0.]), mx.array(0.), mx.array(10.))
        self.assertTrue(out[3].item())
        self.assertEqual(out[1].tolist(), [[False, True]])
        self.assertEqual(out[0].tolist()[0][1], [1., 1., 1.])
        self.assertAlmostEqual(out[2].item(), -20.)

    def test_swap_rejects_two_inactive_boxes(self):
        import mlx.core as mx
        from mlx_relaxation import _compiled_swap_transition, _penalized_energy

        p = mx.array([[[0., 0., 0.], [1., 1., 1.]]])
        d = mx.ones((1, 2, 3))
        profits = mx.array([[5., 20.]])
        active = mx.array([[False, False]])
        containers = mx.array([[6., 6., 6.]])
        energy = _penalized_energy(p, d, profits, active, containers, 10.)
        out = _compiled_swap_transition(exchange=True)(
            p, d, profits, containers, active, energy, mx.array([0]),
            mx.array([1]), mx.array([0.]), mx.array(100.), mx.array(10.))
        self.assertFalse(out[3].item())
        self.assertEqual(out[1].tolist(), active.tolist())

    def test_end_to_end_all_new_operators_and_validation(self):
        from mlx_relaxation import anneal_population

        args = ([[[0., 0., 0.], [1., 0., 0.]]] * 4,
                [[[2., 2., 2.], [2., 2., 2.]]] * 4,
                [[10., 15.]] * 4, [[8., 8., 8.]] * 4,
                [[True, True]] * 4)
        for kwargs in ({"snap_probability": 1.},
                       {"swap_probability": 1.},
                       {"selection_swap_probability": 1.},
                       {"compaction_probability": 1.},
                       {"large_move_probability": 1., "large_move_scale": 5.}):
            result = anneal_population(*args, transitions=3, temperature=1,
                                       seed=9, **kwargs)
            self.assertEqual(len(result[0]), 4)
        with self.assertRaises(ValueError):
            anneal_population(*args, transitions=0, temperature=0, seed=0,
                              snap_probability=.4, swap_probability=.3,
                              selection_swap_probability=.4)
        with self.assertRaises(ValueError):
            anneal_population(*args, transitions=0, temperature=0, seed=0,
                              large_move_scale=0)


if __name__ == "__main__":
    unittest.main()
