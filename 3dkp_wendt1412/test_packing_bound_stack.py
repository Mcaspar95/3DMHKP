"""Validity, regression, timeout and GUI worker lifecycle checks."""
import itertools
import math
import queue
import threading
import unittest
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from packing_bounds import METHODS, MODES, prepare_instance, run_bound, _dependencies
from packing_bound_stack import rawmaps, frontier, tighten, product_rows, build
from test_packing_bounds import instance


@lru_cache(None)
def patterns(C, minimum=1):
    return ((),) + tuple((s,)+tail for s in range(minimum,C+1)
                         for tail in patterns(C-s,s))


# Historical Python implementation and mocked-solver regression tests.
@patch.dict('os.environ', {'PACKING_BOUNDS_BACKEND': 'python'})
class StackTests(unittest.TestCase):
    def test_maps_and_tightened_capacities_against_enumerated_patterns(self):
        for C in range(2,10):
            domain=np.arange(1,C+1)
            for v,b,label in rawmaps(C,domain,'rounding'):
                self.assertLessEqual(max(sum(v[s-1] for s in pat) for pat in patterns(C)),b,label)
            domain=domain[::2]
            for v,b,label in frontier(rawmaps(C,domain,'rounding')):
                values=dict(zip(domain,v))
                exact=max(sum(values[s] for s in pat) for pat in patterns(C)
                          if all(s in values for s in pat))
                self.assertEqual(tighten(C,domain,v),exact)
                self.assertLessEqual(exact,b)

    def test_floor_improves_baseline_and_stages_are_nested(self):
        payload=prepare_instance(instance({i:(3,3,1) for i in range(7)},
                                         {i:1 for i in range(7)},C=(10,7,1)))
        for mode in MODES:
            last=math.inf
            for method in list(METHODS)[3:]:
                result=run_bound(payload,method,mode)
                self.assertLessEqual(result['upper_bound'],last+1e-7)
                self.assertAlmostEqual(result['upper_bound'],7 if method=='Combined cubes + boxes' else 6)
                last=result['upper_bound']

    def test_rotations_and_decimal_profit_in_full_stack(self):
        for rotate in (True,False):
            payload=prepare_instance(instance({1:(5,2,2)},{1:7.5},C=(2,5,2),rotate=rotate))
            for mode in MODES:
                result=run_bound(payload,'Full bound stack',mode)
                self.assertAlmostEqual(result['upper_bound'],7.5 if rotate else 0.)

    def test_known_feasible_dissection_survives_every_row(self):
        _dependencies()
        C=(9,8,7)
        pieces=[(4,8,7),(5,3,7),(5,5,2),(5,5,5)]
        for rotate in (False,True):
            items=[(tuple(reversed(d)) if rotate else d,1) for d in pieces]
            _,_,owners,dims,_=__import__('packing_bounds').box_rows(C,items,rotate)
            y=np.zeros(len(owners))
            for i,d in enumerate(pieces):
                y[next(j for j,(owner,orientation) in enumerate(zip(owners,dims))
                       if owner==i and tuple(orientation)==d)]=1
            for stage in ('floor_mixed','rounding_mixed','data_mixed','full'):
                _,A,b,_=build(C,items,rotate,stage)
                self.assertTrue(np.all(A@y<=b+1e-7),stage)

    def test_large_volume_cross_products_do_not_overflow(self):
        C=(100000,100000,100000)
        dims=np.array([[60000,60000,60000]])
        # Threshold-only generation isolates potentially huge dominance products.
        A,b,_=product_rows(C,dims,'threshold')
        self.assertGreater(A.shape[0],0)
        self.assertTrue(np.all(np.isfinite(A.data)))
        self.assertAlmostEqual(float(np.max(A.toarray().ravel()/b)),1.)

    def test_full_stack_limited_solve_uses_dual(self):
        payload=prepare_instance(instance({1:(6,10,10),2:(6,10,10)},{1:8,2:8}))
        fake=SimpleNamespace(mip_dual_bound=-8.,fun=-8.,status=1,message='limit',row_generation_rounds=1,active_rows=3)
        with patch('packing_bounds._extended_integer_solve',return_value=(fake,'fake backend')):
            result=run_bound(payload,'Full bound stack')
        self.assertEqual(result['upper_bound'],8.)
        self.assertEqual(result['bound_source'],'MIP global dual bound')
        self.assertIn('Time limit',result['status'])

    def test_scipy_fallback_without_highspy(self):
        payload=prepare_instance(instance({1:(6,6,6),2:(6,6,6)},{1:7,2:8}))
        with patch.dict('sys.modules',{'highspy':None}):
            result=run_bound(payload,'Full bound stack')
        self.assertEqual(result['upper_bound'],8)
        self.assertEqual(result['solver'],'SciPy / HiGHS')

    def test_row_generation_rejects_incumbent_violating_omitted_row(self):
        from scipy.sparse import csr_matrix
        from packing_bounds import _extended_integer_solve
        A=csr_matrix([[.5,.5],[2/3,2/3]])
        first=SimpleNamespace(status=0,message='optimal restricted',
                              mip_dual_bound=-2.,x=np.array([1.,1.]))
        second=SimpleNamespace(status=0,message='optimal',
                               mip_dual_bound=-1.,x=np.array([1.,0.]))
        lp=Mock(return_value=SimpleNamespace(success=False))
        with patch('packing_bounds._integer_solve',side_effect=[(first,'fake'),(second,'fake')]) as solve:
            result,_=_extended_integer_solve(np.ones(2),A,A,np.ones(2),10,2.,lp,None,None,None)
        self.assertEqual(solve.call_count,2)
        self.assertEqual(result.fun,-1.)
        self.assertEqual(result.status,0)
        self.assertEqual(result.row_generation_rounds,2)

    def test_solve_progress_carries_safe_watchdog_fallback(self):
        payload=prepare_instance(instance({1:(6,10,10),2:(6,10,10)},{1:8,2:8}))
        messages=[]
        result=run_bound(payload,'Full bound stack',progress=messages.append)
        fallback=next(m['fallback'] for m in messages if m['phase']=='solving')
        self.assertGreaterEqual(fallback['upper_bound'],result['upper_bound'])
        self.assertIsNone(fallback['model_value'])
        self.assertEqual(fallback['bound_source'],'fractional volume')


class PanelLifecycleTests(unittest.TestCase):
    def panel(self):
        from packing_bounds_panel import BoundsPanel
        panel=object.__new__(BoundsPanel)
        panel.gui=SimpleNamespace(stop_event=threading.Event())
        panel.messages=queue.Queue();panel.process=Mock()
        panel.process.is_alive.return_value=True
        panel.after=Mock();panel.status=Mock();panel._cleanup=Mock()
        panel._record_result=Mock();panel._finish=Mock()
        panel.active_limit=1;panel.context='test';panel.active_method='Full bound stack'
        panel.worker_started=0;panel.solver_deadline=None;panel.fallback_result=None
        return panel

    def test_progress_does_not_cleanup_worker(self):
        p=self.panel()
        p.messages.put(('progress',{'phase':'solving','fallback':{'upper_bound':12}}))
        p._poll()
        p._cleanup.assert_not_called()
        self.assertIsNotNone(p.solver_deadline)
        self.assertEqual(p.fallback_result['upper_bound'],12)

    def test_watchdog_terminates_and_reports_fallback(self):
        p=self.panel();p.solver_deadline=0;p.fallback_result={'upper_bound':12,'model_value':None}
        p._poll()
        p._cleanup.assert_called_once()
        self.assertEqual(p._record_result.call_args.args[0]['upper_bound'],12)

    def test_stop_cancels_remaining_families(self):
        p=self.panel();p.pending=['Full bound stack'];p.gui.stop_event.set()
        p._poll()
        self.assertEqual(p.pending,[])
        p._cleanup.assert_called_once();p._finish.assert_called_once()


if __name__=='__main__':unittest.main()
