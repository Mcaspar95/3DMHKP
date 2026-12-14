import unittest
import mlx.core as mx
from adam_penalty_diagnostic import components, cpu_audit, strength_at
from continuous_3dkp import continuous_loss

class PenaltyDiagnosticTests(unittest.TestCase):
    def test_components_match_optimized_loss(self):
        s=mx.array([[[.1,.1,.1,.7],[.2,.2,.2,.8]],[[.1,.1,.1,.4],[.3,.3,.3,.9]]])
        d=mx.full((2,3),.5); profits=mx.array([1.,.8]); mask=mx.array([True,True])
        for strength in [10.,30.,100.]:
            values=components(s,d,profits,mask,.02,.3,strength)
            loss=continuous_loss(s,d,profits,mask,.02,.3,strength).item()
            self.assertAlmostEqual(loss,-mx.sum(values['net_soft_objective']).item(),delta=2e-5)
            self.assertEqual(values['threshold_overlap_pairs'].tolist(),[1,0])
        self.assertEqual(strength_at('ramp',0),10.)
        self.assertEqual(strength_at('ramp',1),100.)

    def test_stronger_overlap_pushes_inclusion_down(self):
        s=mx.array([[[.1,.1,.1,.7],[.2,.2,.2,.8]]])
        args=(mx.full((2,3),.5),mx.array([1.,.8]),mx.array([True,True]),.02,0.)
        low=mx.grad(continuous_loss)(s,*args,10.)
        high=mx.grad(continuous_loss)(s,*args,100.)
        self.assertTrue(mx.all(high[...,3] > low[...,3]).item())

    def test_cpu_audit_does_not_delete_overlaps(self):
        instance={'vehicles':{1:(10,10,10)},'items':{1:(5,5,5),2:(5,5,5)},'revenues':{1:3,2:7}}
        result=cpu_audit([[[0,0,0,1],[0,0,0,1]]],instance,[1,2])[0]
        self.assertEqual(result['selected'],2)
        self.assertEqual(result['threshold_revenue'],10)
        self.assertEqual(result['overlap_pairs'],1)
        self.assertEqual(result['overlap_volume'],125)
        self.assertFalse(result['feasible'])

if __name__=='__main__':
    unittest.main()
