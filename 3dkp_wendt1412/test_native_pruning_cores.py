import unittest
from unittest.mock import patch
from direct_packing_class import direct_packing_class_oracle,packing_class_with_core
from test_exact_benders import grid_pack
from test_packing_class_oracle import grid_feasible


class NativePruningCoreTests(unittest.TestCase):
    def test_conservative_scale_prunes_volume_feasible_squares(self):
        dims=[(2,2,1)]*5;ins={'items':dict(enumerate(dims))};stats={}
        status,_=direct_packing_class_oracle(ins,ins['items'],(5,5,1),stats=stats)
        self.assertEqual(status,'INFEASIBLE');self.assertGreater(stats['scale_prunes'],0)
        self.assertFalse(grid_feasible(dims,(5,5,1)))

    def test_clique_and_scale_lifting_feasible(self):
        dims=[(1,2,1),(1,2,2),(2,4,2)]
        ins={'items':dict(enumerate(dims))};stats={}
        status,_=direct_packing_class_oracle(ins,ins['items'],(5,5,2),stats=stats)
        self.assertTrue(grid_feasible(dims,(5,5,2)))
        self.assertEqual(status,'FEASIBLE')
        self.assertGreater(stats['exact_clique_checks'],0)
        self.assertGreater(stats['scale_lifts'],0)

    def test_symmetric_clique_augmentation_preserves_witness(self):
        dims=[(3,3,1),(4,3,1),(3,1,1),(3,1,1)]
        ins={'items':dict(enumerate(dims))};stats={}
        status,_=direct_packing_class_oracle(ins,ins['items'],(5,5,2),stats=stats)
        self.assertTrue(grid_feasible(dims,(5,5,2)))
        self.assertEqual(status,'FEASIBLE');self.assertGreater(stats['orbit_clique_forces'],0)

    def test_core_shrinks_and_is_independently_infeasible(self):
        for rotate in (False,True):
            ins={'items':{0:(1,1,1),1:(2,2,2),2:(2,2,2)},'allow_rotations':rotate}
            answer=packing_class_with_core(ins,ins['items'],(3,3,3),time_limit=2)
            self.assertEqual(answer['status'],'INFEASIBLE')
            self.assertEqual(answer['core'],[1,2])
            oracle=grid_pack if rotate else grid_feasible
            self.assertFalse(oracle([ins['items'][i] for i in answer['core']],(3,3,3)))

    def test_unknown_deletion_keeps_certified_core(self):
        ins={'items':{0:(2,2,2),1:(2,2,2)}}
        with patch('direct_packing_class.direct_packing_class_oracle',side_effect=[('INFEASIBLE',None),('UNKNOWN',None),('UNKNOWN',None)]):
            answer=packing_class_with_core(ins,ins['items'],(3,3,3),time_limit=1)
        self.assertEqual(answer['core'],[0,1])

    def test_no_core_for_unknown(self):
        ins={'items':{0:(2,2,2),1:(2,2,2)}}
        answer=packing_class_with_core(ins,ins['items'],(3,3,3),time_limit=0)
        self.assertEqual(answer['status'],'UNKNOWN');self.assertEqual(answer['core'],[])


if __name__=='__main__':unittest.main()
