import unittest
from unittest.mock import patch
from metaheuristics import simulated_annealing, validate_solution
from test_sa_directed import fixture

class OptionsTests(unittest.TestCase):
    def test_invalid_options(self):
        for value in (-.1,1.1,float('nan')):
            with self.assertRaisesRegex(ValueError,'single_axis_probability'):
                simulated_annealing(fixture(),single_axis_probability=value)
        with self.assertRaisesRegex(ValueError,'original MLX'):
            simulated_annealing(fixture(),absolute_backend='native',single_axis_probability=.5)

class MetalTests(unittest.TestCase):
    def test_axis_mask_and_compaction_share_axis(self):
        import mlx_relaxation as kernel
        captured=[]
        original=kernel._compiled_anneal_transition
        def factory(*args,**kwargs):
            transition=original(*args,**kwargs)
            def record(*inputs):
                captured.extend(inputs[7].tolist())
                return transition(*inputs)
            return record
        args=([[[10.,10.,10.]]]*32,[[[1.,1.,1.]]]*32,[[10.]]*32,[[30.,30.,30.]]*32,[[True]]*32,3,100.,11)
        for bias in (0,2):
            captured.clear()
            with patch.object(kernel,'_compiled_anneal_transition',side_effect=factory):
                kernel.anneal_population(*args,single_axis_probability=1,compaction_bias=bias)
            self.assertTrue(all(sum(v!=0 for v in row)==1 for row in captured))
            self.assertEqual({next(i for i,v in enumerate(row) if v!=0) for row in captured},{0,1,2})
    def test_zero_preserves_baseline(self):
        from mlx_relaxation import anneal_population
        args=([[[2.,2.,2.]]],[[[1.,1.,1.]]],[[10.]],[[8.,8.,8.]],[[True]],4,10.,3)
        self.assertEqual(anneal_population(*args,compaction_bias=2),
                         anneal_population(*args,compaction_bias=2,single_axis_probability=0))
    def test_solver_integration(self):
        for dispatch in ('staged','homogeneous'):
            result=simulated_annealing(fixture(),iterations=4,population_size=2,seed=3,
                cooperative_interval=2,single_axis_probability=.5,dispatch=dispatch,
                overlap_directed_probability=.25,mlx_compaction_bias=2)
            validate_solution(fixture(),result)

if __name__=='__main__':unittest.main()
