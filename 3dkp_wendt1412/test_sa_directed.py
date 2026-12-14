import unittest
import math
from metaheuristics import Decoder, Candidate, Placement, simulated_annealing, validate_solution


def fixture():
    return dict(m=1,items={1:(2,2,2),2:(2,2,2)},revenues={1:10.,2:15.},
                vehicles={1:(6,6,6)},gamma=0,costs={})

class MultiplierTests(unittest.TestCase):
    def test_multiplier_scales_penalty_not_revenue(self):
        instance=fixture(); candidate=Candidate((1,1),(0,1))
        boxes=[Placement(1,(0,0,0),(2,2,2)),Placement(2,(1,0,0),(2,2,2))]
        results=[Decoder(instance,absolute_backend='native',penalize_overlaps=True,
                         overlap_penalty_multiplier=m)._finish_decode(candidate,{1:[]},{1:boxes}) for m in (1,5)]
        self.assertAlmostEqual(25-results[1].objective,5*(25-results[0].objective))
        self.assertEqual(results[0].overlap_violation,results[1].overlap_violation)
    def test_invalid_options(self):
        for kwargs in ({'overlap_penalty_multiplier':0}, {'overlap_penalty_multiplier':math.inf},
                       {'overlap_directed_probability':1.1},
                       {'overlap_directed_probability':.2,'absolute_backend':'native'},
                       {'overlap_penalty_multiplier':2,'penalty_mode':'profit'}):
            with self.assertRaises(ValueError): simulated_annealing(fixture(),**kwargs)

class DirectedMetalTests(unittest.TestCase):
    def test_separation_and_fallback(self):
        import mlx.core as mx
        from mlx_relaxation import _overlap_directed_displacement
        # Containment requires distance to a separating face, not overlap depth.
        p=mx.array([[[2.,2.,2.],[0.,0.,0.]],[[0.,0.,0.],[3.,0.,0.]]])
        d=mx.array([[[1.,1.,1.],[5.,5.,5.]],[[1.,1.,1.],[1.,1.,1.]]])
        active=mx.array([[True,True],[True,True]])
        move,found=_overlap_directed_displacement(p,d,active,mx.array([[10.,10.,10.]]*2),mx.array([0,0]),mx.ones((2,3)),True)
        self.assertEqual(found.tolist(),[True,False])
        self.assertEqual(move.tolist()[1],[1.,1.,1.])
        moved=(p[:,0,:]+move).tolist()[0]
        self.assertTrue(any(moved[a]>=5 for a in range(3)))
        self.assertTrue(all(v>=0 for v in moved))
    def test_directed_transition_reduces_overlap_at_zero_temperature(self):
        import mlx.core as mx
        from mlx_relaxation import _compiled_anneal_transition, _penalized_energy
        p=mx.array([[[0.,0.,0.],[1.,0.,0.]]]);d=mx.full((1,2,3),2.)
        f=mx.array([[10.,15.]]);c=mx.array([[6.,6.,6.]]);a=mx.array([[True,True]])
        e=_penalized_energy(p,d,f,a,c,10.)
        new,mask,energy,accepted=_compiled_anneal_transition(overlap_directed=True)(
            p,d,f,c,a,e,mx.array([1]),mx.zeros((1,3)),mx.array([True]),mx.array([.5]),mx.array(0.),mx.array(10.))
        self.assertTrue(accepted.item());self.assertEqual(mask.tolist(),a.tolist())
        self.assertAlmostEqual(energy.item(),-25.)
        self.assertLess(energy.item(),e.item())
    def test_end_to_end_and_energy_parity(self):
        from mlx_relaxation import _penalized_energy
        import mlx.core as mx
        for force in ('original','box','packing'):
            result=simulated_annealing(fixture(),iterations=4,population_size=2,
                cooperative_interval=2,absolute_backend='mlx',force_acceptance=force,
                overlap_penalty_multiplier=5,overlap_directed_probability=.5 if force=='original' else 0,
                dispatch='homogeneous' if force=='original' else 'staged',seed=3)
            validate_solution(fixture(),result)
        decoder=Decoder(fixture(),absolute_backend='native',penalize_overlaps=True,overlap_penalty_multiplier=5)
        boxes=[Placement(1,(0,0,0),(2,2,2)),Placement(2,(1,0,0),(2,2,2))]
        sol=decoder._finish_decode(Candidate((1,1),(0,1)),{1:[]},{1:boxes})
        energy=_penalized_energy(mx.array([[b.position for b in boxes]],dtype=mx.float32),
            mx.array([[b.dims for b in boxes]],dtype=mx.float32),mx.array([[10.,15.]]),
            mx.array([[True,True]]),mx.array([[6.,6.,6.]]),decoder.overlap_penalty)
        self.assertAlmostEqual(energy.item(),-sol.objective,places=4)

if __name__=='__main__':unittest.main()
