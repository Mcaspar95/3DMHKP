import random
import unittest
from metaheuristics import Candidate, Decoder, _fresh_reinsertions, _absolute_neighbor, _cooperative_neighbor

class ReinsertionTests(unittest.TestCase):
    def test_native_freezing_and_reinsertion(self):
        instance=dict(m=1,items={1:(1,1,1)},revenues={1:10.},vehicles={1:(3,3,3)},gamma=0,costs={})
        d=Decoder(instance,penalize_overlaps=True,clip_bounds=False)
        genome=(((0,),(0,),(0,),(0,)),)
        old=Candidate((0,),(0,),genome,(((100.,100.,100.),),))
        proposal=Candidate((1,),(0,),genome,old.absolute_positions)
        new=_fresh_reinsertions(old,proposal,d,random.Random(1))
        self.assertTrue(all(0 <= x <= 2 for x in new.absolute_positions[0][0]))
        # Seed 1 chooses the translation branch; excluded coordinates must stay put.
        self.assertEqual(_absolute_neighbor(old,d,random.Random(1)),old)
        new=_cooperative_neighbor(old,proposal,{1},d,random.Random(2))
        self.assertTrue(all(0 <= x <= 2 for x in new.absolute_positions[0][0]))

    def test_gpu_freeze_reinsert_and_reject(self):
        import mlx.core as mx
        from mlx_relaxation import _compiled_anneal_transition
        from mlx_force_sa import _transition
        p=mx.array([[[100.,100.,100.]]]); c=mx.array([[3.,3.,3.]])
        profits=mx.array([[10.]]); active=mx.array([[False]]); energy=mx.array([0.])
        for clip in (False,True):
            for mode in ('original','box','packing'):
                def run(toggle,dims):
                    if mode=='original':
                        return _compiled_anneal_transition('profit',clip,2.)(p,dims,profits,c,active,energy,
                            mx.array([0]),mx.array([[7.,7.,7.]]),mx.array([toggle]),mx.array([.5]),0.,1.,
                            mx.array([[.1,.4,.9]]))
                    return _transition(mode,'profit',clip,2.)(p,dims,profits,c,active,energy,
                        mx.array([[[7.,7.,7.]]]),mx.array([[toggle]]),mx.array([[.5]]),0.,1.,3.,
                        mx.array([[[.1,.4,.9]]]))
                out=run(False,mx.ones((1,1,3)))
                self.assertEqual(out[0].tolist(),p.tolist())
                out=run(True,mx.ones((1,1,3)))
                self.assertEqual(out[1].tolist(),[[True]])
                for actual, expected in zip(out[0].tolist()[0][0],(.2,.8,1.8)):
                    self.assertAlmostEqual(actual,expected,places=6)
                self.assertAlmostEqual(out[2].item(),-10.)
                out=run(True,mx.ones((1,1,3))*10)
                self.assertEqual(out[0].tolist(),p.tolist())
                self.assertEqual(out[1].tolist(),[[False]])

if __name__=='__main__':
    unittest.main()
