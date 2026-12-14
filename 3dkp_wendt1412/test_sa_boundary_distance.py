import unittest
from metaheuristics import Candidate, Decoder, simulated_annealing

class BoundaryDistanceTests(unittest.TestCase):
    def test_cpu_penalty_grows_and_excluded_boxes_are_free(self):
        instance=dict(m=1,items={1:(1,1,1)},revenues={1:10.},vehicles={1:(2,2,2)},gamma=0,costs={})
        genome=(((0,),(0,),(0,),(0,)),)
        d=Decoder(instance,penalize_overlaps=True,penalty_mode='profit',clip_bounds=False,boundary_strength=2)
        def score(x,assignment=1):
            return d.decode(Candidate((assignment,),(0,),genome,(((x,0.,0.),),))).objective
        self.assertEqual(score(-2),-8)
        self.assertEqual(score(-4),-32)
        self.assertEqual(score(-4,0),0)
        self.assertEqual(score(0),10)

    def test_gpu_energy_and_zero_temperature_outward_rejection(self):
        import mlx.core as mx
        from mlx_relaxation import _penalized_energy, _compiled_anneal_transition
        from mlx_force_sa import _transition
        p=mx.array([[[-2.,0.,0.]]]); d=mx.ones((1,1,3)); f=mx.array([[10.]])
        c=mx.array([[2.,2.,2.]]); active=mx.array([[True]])
        for mode in ('volume','profit'):
            energy=_penalized_energy(p,d,f,active,c,3.,mode,2.)
            self.assertAlmostEqual(energy.item(),8. if mode=='profit' else 1.)
            out=_compiled_anneal_transition(mode,False,2.)(p,d,f,c,active,energy,
                mx.array([0]),mx.array([[-2.,0.,0.]]),mx.array([False]),mx.array([.5]),0.,3.)
            self.assertEqual(out[0].tolist(),p.tolist())
            for acceptance in ('box','packing'):
                out=_transition(acceptance,mode,False,2.)(p,d,f,c,active,energy,
                    mx.array([[[-2.,0.,0.]]]),mx.array([[False]]),mx.array([[.5]]),0.,3.,0.)
                self.assertEqual(out[0].tolist(),p.tolist())
                self.assertAlmostEqual(out[2].item(),energy.item())

    def test_all_modes_cpu_gpu_agree(self):
        from test_sa_penalty_options import fixture
        for mode in ('original','box','packing'):
            for penalty in ('volume','profit'):
                frames=[]
                simulated_annealing(fixture(),iterations=3,population_size=2,cooperative_interval=1,
                    absolute_backend='mlx',force_acceptance=mode,penalty_mode=penalty,clip_bounds=False,
                    boundary_strength=2.,initial_temperature=1000,seed=7,capture_population=True,
                    progress_callback=frames.append)
                for frame in frames:
                    for member in frame.population_members:
                        if member.penalized_energy is not None:
                            self.assertAlmostEqual(member.objective,-member.penalized_energy,places=3)

if __name__ == '__main__':
    unittest.main()
