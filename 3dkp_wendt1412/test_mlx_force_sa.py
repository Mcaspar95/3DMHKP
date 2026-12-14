import mlx.core as mx
from mlx_force_sa import _transition, _forces
from mlx_relaxation import _penalized_energy
from metaheuristics import simulated_annealing
import test_metaheuristics as fixtures
def test_force_acceptance_and_integration():
    p=mx.array([[[0.,0.,0.],[2.,0.,0.]]]); d=mx.ones((1,2,3))
    f=mx.ones((1,2)); c=mx.array([[3.,1.,1.]]); active=mx.array([[True,True]])
    e=_penalized_energy(p,d,f,active,c,2.)
    noise=mx.array([[[1.,0.,0.],[-1.,0.,0.]]])
    for mode in ('box','packing'):
        out=_transition(mode)(p,d,f,c,active,e,noise,mx.array([[False,False]]),mx.array([[.5,.5]]),0.,2.,0.)
        energy=out[2].item()
        assert abs(energy - (0. if mode=='box' else -2.)) < 1e-6, (mode,energy)
        assert abs(energy-_penalized_energy(out[0],d,f,out[1],c,2.).item()) < 1e-6
    force=_forces(mx.zeros((1,2,3)),d,active).tolist()[0]
    assert force[0][0] < 0 and force[1][0] > 0
    for mode in ('box','packing'):
        frames=[]
        result=simulated_annealing(fixtures.MetaheuristicTests.two_item_instance(container=(3,3,3)),
            iterations=3,population_size=2,cooperative_interval=1,force_acceptance=mode,
            capture_population=True,progress_callback=frames.append,seed=3)
        assert result.absolute_backend=='mlx'
        for frame in frames:
            for member in frame.population_members:
                if member.penalized_energy is not None:
                    assert abs(member.objective+member.penalized_energy)<1e-4
    print('Both GPU modes: coupled-move counterexample, true energy, force tie-breaking, and SA integration passed')
