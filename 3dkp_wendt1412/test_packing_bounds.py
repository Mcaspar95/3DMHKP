import math
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from packing_bounds import (prepare_instance,run_bound,METHODS,MODES,_dependencies,
                            axis_maps,cube_partition)


def instance(items,revenues,C=(10,10,10),rotate=True):
    return {'name':'test','m':1,'vehicles':{1:C},'items':items,
            'revenues':revenues,'allow_rotations':rotate}

# Historical Python implementation and mocked-solver regression tests.
@patch.dict('os.environ', {'PACKING_BOUNDS_BACKEND': 'python'})
class PackingBoundsTests(unittest.TestCase):
    def test_integer_vs_lp_and_decimal_profit(self):
        p=prepare_instance(instance({1:(6,10,10),2:(6,10,10)},{1:7.5,2:7.5}))
        self.assertAlmostEqual(run_bound(p,'Volume',MODES[0])['upper_bound'],7.5)
        self.assertAlmostEqual(run_bound(p,'Volume',MODES[1])['upper_bound'],12.5)

    def test_cubes_and_half_integer_threshold(self):
        p=prepare_instance(instance({1:(6,6,6),2:(6,6,6),3:(6,6,6)},{1:8,2:7,3:6},C=(11,11,11)))
        for method in METHODS:
            value=run_bound(p,method)['upper_bound']
            self.assertEqual(value,21 if method=='Volume' else 8)
        _dependencies()
        maps=axis_maps(11,[6]);self.assertTrue(any(v[0]==11 for q,v in maps))

    def test_rotation_and_impossible_items(self):
        data=instance({1:(5,2,2),2:(99,99,99)},{1:7,2:100},C=(2,5,2))
        p=prepare_instance(data);self.assertEqual(p['excluded'],1)
        self.assertEqual(run_bound(p,'Original boxes')['upper_bound'],7)
        data['allow_rotations']=False;p=prepare_instance(data)
        self.assertEqual(p['excluded'],2);self.assertEqual(run_bound(p)['upper_bound'],0)

    def test_unit_cubes_and_empty(self):
        p=prepare_instance(instance({1:(1,1,1)},{1:3}))
        for method in METHODS:self.assertEqual(run_bound(p,method)['upper_bound'],3)
        self.assertEqual(run_bound(prepare_instance(instance({},{})))['upper_bound'],0)

    def test_time_limit_uses_dual_not_incumbent(self):
        p=prepare_instance(instance({1:(6,10,10),2:(6,10,10)},{1:8,2:8}))
        fake=SimpleNamespace(mip_dual_bound=-12.,fun=-8.,status=1,message='time limit')
        with patch('scipy.optimize.milp',return_value=fake):r=run_bound(p)
        self.assertEqual(r['upper_bound'],12);self.assertEqual(r['model_value'],8)
        self.assertIn('Time limit',r['status'])

    def test_time_limit_without_incumbent(self):
        p=prepare_instance(instance({1:(6,10,10),2:(6,10,10)},{1:8,2:8}))
        fake=SimpleNamespace(mip_dual_bound=None,fun=None,status=1,message='time limit')
        with patch('scipy.optimize.milp',return_value=fake):r=run_bound(p)
        self.assertEqual(r['upper_bound'],13);self.assertIsNone(r['model_value'])

    def test_validation(self):
        d=instance({1:(1,1,1)},{1:2});d['m']=2
        with self.assertRaises(ValueError):prepare_instance(d)
        with self.assertRaises(ValueError):prepare_instance(instance({1:(1.5,1,1)},{1:2}))
        p=prepare_instance(instance({1:(1,1,1)},{1:2}))
        for t in [0,-1,math.inf,math.nan]:
            with self.assertRaises(ValueError):run_bound(p,time_limit=t)

if __name__=='__main__':unittest.main()
