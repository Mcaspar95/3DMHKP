import unittest
from unittest.mock import patch
from metaheuristics import simulated_annealing, validate_solution


def fixture():
    return dict(m=1, items={1:(1,2,3),2:(2,1,3)}, revenues={1:10.,2:15.},
                vehicles={1:(5,5,5)},gamma=0,costs={})

class NativeArchiveTests(unittest.TestCase):
    def test_final_feasible_and_live_population(self):
        frames=[]
        result=simulated_annealing(fixture(),iterations=12,population_size=3,
            cooperative_interval=2,parallel_workers=1,absolute_backend='native',
            seed=7,progress_interval=2,capture_population=True,progress_callback=frames.append)
        validate_solution(fixture(),result)
        previous=-1
        for frame in frames:
            validate_solution(fixture(),frame.best_feasible_solution)
            self.assertGreaterEqual(frame.best_feasible_solution.objective,previous)
            previous=frame.best_feasible_solution.objective
            self.assertEqual(frame.objective,max(x.objective for x in frame.population_members))
        self.assertEqual(result.objective,result.best_feasible_solution.objective)
        self.assertIsNotNone(result.best_penalized_solution)

    def test_invalid_dispatch(self):
        with self.assertRaises(ValueError):simulated_annealing(fixture(),dispatch='invalid')
        with self.assertRaisesRegex(ValueError,'only for original MLX'):
            simulated_annealing(fixture(),dispatch='homogeneous',absolute_backend='native')


class MetalArchiveTests(unittest.TestCase):
    def test_archive_keeps_intermediate_feasible_layout(self):
        import mlx.core as mx
        from mlx_feasible_archive import FeasibleArchive
        p=mx.array([[[0.,0.,0.],[2.,0.,0.]]]);d=mx.ones((1,2,3));a=mx.array([[True,True]])
        c=mx.array([[4.,4.,4.]]);f=mx.array([[10.,15.]])
        archive=FeasibleArchive(p,d,a);archive.update(p,d,a,f,c)
        archive.update(mx.zeros_like(p),d,a,f,c) # Both overlap: reject archive update.
        archive.update(p,d,mx.array([[True,False]]),f,c) # Valid but lower revenue.
        out=archive.export()
        self.assertEqual(out[0],p.tolist());self.assertEqual(out[2],a.tolist())
        self.assertEqual(archive.revenue.item(),25.)

    def test_homogeneous_preserves_cpu_valid_archive(self):
        for mode in ('volume','profit'):
            frames=[]
            with patch('metaheuristics.ProcessPoolExecutor',side_effect=AssertionError('CPU pool')):
                result=simulated_annealing(fixture(),iterations=20,population_size=3,seed=5,
                    cooperative_interval=5,dispatch='homogeneous',penalty_mode=mode,
                    clip_bounds=False,boundary_strength=2,rotation_probability=1.,
                    capture_population=True,progress_interval=5,progress_callback=frames.append)
            self.assertEqual(result.sa_dispatch,'homogeneous')
            validate_solution(fixture(),result)
            for frame in frames:
                validate_solution(fixture(),frame.best_feasible_solution)
                self.assertEqual(frame.objective,max(s.objective for s in frame.population_members))

    def test_staged_and_force_archives(self):
        for force in ('original','box','packing'):
            result=simulated_annealing(fixture(),iterations=4,population_size=2,seed=3,
                cooperative_interval=2,absolute_backend='mlx',force_acceptance=force)
            validate_solution(fixture(),result)
            self.assertTrue(result.is_feasible)

    def test_dispatch_zero_rotation_matches_staged(self):
        from mlx_relaxation import anneal_population
        args=([[[0.,0.,0.]]],[[[1.,2.,3.]]],[[10.]],[[5.,5.,5.]],[[True]],5,10.,3)
        self.assertEqual(anneal_population(*args,dispatch='staged'),
                         anneal_population(*args,dispatch='homogeneous'))

if __name__=='__main__':unittest.main()
