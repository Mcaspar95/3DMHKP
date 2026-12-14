import unittest

class RotationTests(unittest.TestCase):
    def test_change_reject_clip_and_cube(self):
        import mlx.core as mx
        from mlx_sa_rotation import rotation_step
        from mlx_relaxation import _penalized_energy
        for mode in ('box','packing'):
            for penalty in ('volume','profit'):
                p=mx.zeros((1,1,3));d=mx.array([[[1.,2.,3.]]]);profits=mx.array([[10.]])
                active=mx.array([[True]])
                def run(c,clip=False,pos=p,dims=d,mask=active):
                    e=_penalized_energy(pos,dims,profits,mask,c,2.,penalty,2.)
                    return rotation_step(mode,penalty,clip,2.)(pos,dims,profits,c,mask,e,
                        active,mx.array([[.1]]),mx.array([[.5]]),0.,2.)
                out=run(mx.array([[4.,4.,4.]]))
                self.assertNotEqual(out[1].tolist(),d.tolist())
                self.assertEqual(sorted(out[1].tolist()[0][0]),[1.,2.,3.])
                self.assertAlmostEqual(out[2].item(),-10.)
                out=run(mx.array([[1.,2.,3.]]))
                self.assertEqual(out[1].tolist(),d.tolist())
                out=run(mx.array([[4.,4.,4.]]),dims=mx.ones((1,1,3)))
                self.assertEqual(out[1].tolist(),[[[1.,1.,1.]]])
                out=run(mx.array([[4.,4.,4.]]),mask=mx.array([[False]]))
                self.assertEqual(out[1].tolist(),d.tolist())
                out=run(mx.array([[4.,4.,4.]]),clip=True,pos=mx.array([[[3.,2.,1.]]]))
                self.assertTrue(all(x+y<=4 for x,y in zip(out[0].tolist()[0][0],out[1].tolist()[0][0])))

    def test_returned_dimensions_match_current_and_archive_energy(self):
        import mlx.core as mx
        from mlx_relaxation import anneal_population,_penalized_energy
        from mlx_force_sa import anneal_force_population
        for mode in ('original','box','packing'):
            fn=anneal_population if mode=='original' else anneal_force_population
            extra={} if mode=='original' else {'mode':mode}
            p=[[[0.,0.,0.],[2.,0.,0.]]];d=[[[1.,2.,3.],[2.,1.,3.]]]
            f=[[10.,15.]];c=[[5.,5.,5.]];a=[[True,True]]
            out=fn(p,d,f,c,a,12,100.,5,overlap_penalty=2.,rotation_probability=1.,return_dimensions=True,**extra)
            for pi,ai,ei,di in ((0,1,4,7),(2,3,5,8)):
                actual=_penalized_energy(mx.array(out[pi]),mx.array(out[di]),mx.array(f),mx.array(out[ai]),mx.array(c),2.).item()
                self.assertAlmostEqual(actual,out[ei][0],places=4)

if __name__=='__main__': unittest.main()
