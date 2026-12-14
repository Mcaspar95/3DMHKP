import unittest
import mlx.core as mx
from spring_3dkp_experiment import kernels, valid, initialize

class SpringTests(unittest.TestCase):
    def test_containment_and_coincident_centers_separate(self):
        step,feasible=kernels()
        # Both centers are (5,5,5); intersection volume has a containment plateau.
        p=mx.array([[[0.,0.,0.],[4.,4.,4.]]]);d=mx.array([[10.,10.,10.],[2.,2.,2.]])
        active=mx.array([[True,True]]);container=mx.array([30.,30.,30.]);v=mx.zeros_like(p)
        original=p.tolist()
        for _ in range(200):
            p,v=step(p,v,d,active,container,mx.array(.8),mx.zeros((1,1,3)),mx.zeros_like(p))
        self.assertTrue(feasible(p,d,active,container).item())
        self.assertTrue(valid(p.tolist()[0],[True,True],d.tolist(),container.tolist()))
        self.assertNotEqual(original,p.tolist())

    def test_walls_and_inactive_boxes(self):
        step,_=kernels();p=mx.array([[[.01,.01,.01],[2.,2.,2.]]]);d=mx.array([[1.,1.,1.],[1.,1.,1.]])
        active=mx.array([[True,False]])
        q,v=step(p,mx.zeros_like(p),d,active,mx.array([5.,5.,5.]),mx.array(0.),mx.array([[[-1.,-1.,-1.]]]),mx.zeros_like(p))
        self.assertEqual(q.tolist(),[[[0.,0.,0.],[2.,2.,2.]]])
        self.assertEqual(v.tolist(),[[[0.,0.,0.],[0.,0.,0.]]])

    def test_initialization_and_strict_audit(self):
        p,a,d,c,_,_=initialize()
        self.assertTrue(all(valid(pp,aa,d,c) for pp,aa in zip(mx.array(p).tolist(),a)))
        self.assertFalse(valid([[0.,0.,0.],[.5,0.,0.]],[True,True],[[1.,1.,1.]]*2,[3.,3.,3.]))
        self.assertFalse(valid([[-1e-9,0.,0.]],[True],[[1.,1.,1.]],[3.,3.,3.]))

if __name__=='__main__':unittest.main()
