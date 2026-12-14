import unittest
import mlx.core as mx
from continuous_3dkp import adam_step
from adam_timescale_diagnostic import timescale_step

class TimescaleTests(unittest.TestCase):
    def inputs(self):
        state=mx.array([[[.1,.1,.1,.6],[.15,.15,.15,.7]]])
        return state,mx.zeros_like(state),mx.zeros_like(state),mx.array([[.4,.4,.4],[.4,.4,.4]]),mx.array([1.,.8]),mx.array([True,True]),mx.array(.01),mx.array(.1)

    def test_baseline_matches_existing_adam(self):
        x=self.inputs(); left=x[:3]; right=x[:3]
        for i in range(1,6):
            left=adam_step()(*left,*x[3:],mx.array(float(i)))
            right=timescale_step('baseline')(*right,*x[3:],mx.array(float(i)))
        for a,b in zip(left,right):
            self.assertLess(mx.max(mx.abs(a-b)).item(),1e-6)

    def test_freeze_and_independent_clock(self):
        x=self.inputs(); current=x[:3]; step=timescale_step('alternate10')
        for i in range(1,110):
            current=step(*current,*x[3:],mx.array(float(i)))
        for a,b in zip(current,x[:3]):
            self.assertEqual(mx.max(mx.abs(a[...,3]-b[...,3])).item(),0.)
        self.assertGreater(mx.max(mx.abs(current[0][...,:3]-x[0][...,:3])).item(),0.)
        updated=step(*current,*x[3:],mx.array(110.))
        delta=mx.abs(updated[0][...,3]-current[0][...,3])
        self.assertGreater(mx.max(delta).item(),0.)
        self.assertLessEqual(mx.max(delta).item(),.00301)
        frozen=step(*updated,*x[3:],mx.array(111.))
        for a,b in zip(frozen,updated):
            self.assertEqual(mx.max(mx.abs(a[...,3]-b[...,3])).item(),0.)

if __name__=='__main__': unittest.main()
