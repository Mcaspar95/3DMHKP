import random
import unittest
from metaheuristics import Candidate, Decoder, simulated_annealing


def fixture():
    return dict(m=1, n=3, gamma=0, items={1:(1,1,1),2:(1,1,1),3:(1,1,1)},
        revenues={1:3.,2:5.,3:7.}, vehicles={1:(3,3,3)}, costs={})


def candidate(positions, assignment=(1,1,1)):
    seq=(0,1,2)
    return Candidate(assignment, seq, ((seq,seq,seq,seq),), (tuple(positions),))


class PenaltyOptionsTests(unittest.TestCase):
    def test_profit_once_and_deselection(self):
        d=Decoder(fixture(), penalize_overlaps=True, penalty_mode='profit', clip_bounds=False)
        p=((-0.2,0,0),(0,0,0),(2,2,2))
        a=d.decode(candidate(p))
        self.assertEqual(a.objective, 7.)  # Box 1 both overlaps and protrudes, charged once.
        b=d.decode(candidate(p,(0,1,1)))
        self.assertEqual(b.objective, 12.)  # Removing box 1 restores box 2's profit.
        self.assertEqual(d.decode(candidate(((0,0,0),(1,0,0),(2,0,0)))).objective,15.)

    def test_gpu_cpu_and_isolated_deltas(self):
        import mlx.core as mx
        from mlx_relaxation import _penalized_energy
        from mlx_force_sa import _profit_box_delta
        rng=random.Random(55)
        for _ in range(12):
            p=[tuple(rng.uniform(-.5,2.5) for _ in range(3)) for _ in range(3)]
            q=[tuple(rng.uniform(-.5,2.5) for _ in range(3)) for _ in range(3)]
            active=[rng.choice((True,False)) for _ in range(3)]
            selected=[rng.choice((True,False)) for _ in range(3)]
            args=[mx.array([x]) for x in (p,q,[(1.,1.,1.)]*3,[3.,5.,7.],active,selected,[(3.,3.,3.)])]
            # Container has one fewer axis than positions.
            args[-1]=mx.array([[3.,3.,3.]])
            delta=_profit_box_delta(*args).tolist()[0]
            d=Decoder(fixture(),penalize_overlaps=True,penalty_mode='profit')
            old=d.decode(candidate(p,tuple(map(int,active))))
            gpu=_penalized_energy(args[0],args[2],args[3],args[4],args[-1],8.,'profit').item()
            self.assertAlmostEqual(gpu,-old.objective)
            for i in range(3):
                moved=p.copy(); moved[i]=q[i]
                mask=active.copy(); mask[i]=selected[i]
                new=d.decode(candidate(moved,tuple(map(int,mask))))
                self.assertAlmostEqual(delta[i],old.objective-new.objective)

    def test_clipping_switch_and_inward_force(self):
        import mlx.core as mx
        from mlx_relaxation import _compiled_anneal_transition, _penalized_energy
        from mlx_force_sa import _forces, _transition
        p=mx.array([[[0.,0.,0.]]]); dims=mx.ones((1,1,3)); profits=mx.array([[5.]])
        containers=mx.array([[2.,2.,2.]]); active=mx.array([[True]])
        energy=_penalized_energy(p,dims,profits,active,containers,2.,'profit')
        for clip in (False,True):
            out=_compiled_anneal_transition('profit',clip)(p,dims,profits,containers,active,energy,
                mx.array([0]),mx.array([[-2.,0.,0.]]),mx.array([False]),mx.array([0.]),1e6,2.)
            self.assertEqual(out[0].tolist()[0][0][0], 0. if clip else -2.)
            for mode in ('box','packing'):
                out=_transition(mode,'profit',clip)(p,dims,profits,containers,active,energy,
                    mx.array([[[-2.,0.,0.]]]),mx.array([[False]]),mx.array([[0.]]),1e6,2.,0.)
                self.assertEqual(out[0].tolist()[0][0][0], 0. if clip else -2.)
        force=_forces(mx.array([[[-2.,0.,0.]]]),dims,active,containers).tolist()
        self.assertGreater(force[0][0][0],0)

    def test_all_sa_modes_report_actual_profit_energy(self):
        for mode in ('original','box','packing'):
            frames=[]
            simulated_annealing(fixture(), iterations=3,population_size=2,cooperative_interval=1,
                absolute_backend='mlx',force_acceptance=mode,penalty_mode='profit',clip_bounds=False,
                seed=7,capture_population=True,progress_callback=frames.append)
            for frame in frames:
                for s in frame.population_members:
                    if s.penalized_energy is not None:
                        self.assertAlmostEqual(s.objective,-s.penalized_energy,places=4)

if __name__ == '__main__':
    unittest.main()
