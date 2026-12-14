import itertools
import hashlib
import json
import random
import unittest
from unittest.mock import patch
from packing_integrated import solve,solve_search_handoff
from packing_geometry import validate_packing
from packing_bounds import prepare_instance


def brute(items,profits,C,rotate):
    def fit(todo,placed):
        if not todo:return True
        for d in sorted(set(itertools.permutations(todo[0])) if rotate else {todo[0]}):
            for pos in itertools.product(*(range(c-s+1) for c,s in zip(C,d))):
                if all(any(pos[k]+d[k]<=q[k] or q[k]+s[k]<=pos[k] for k in range(3)) for q,s in placed):
                    if fit(todo[1:],placed+[(pos,d)]):return True
        return False
    best=0
    for select in itertools.product((0,1),repeat=len(items)):
        value=sum(p for p,x in zip(profits,select) if x)
        if value>best and fit([d for d,x in zip(items,select) if x],[]):best=value
    return best


class IntegratedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compile once outside individual search time budgets.
        from packing_bounds_backend import native_enabled
        if native_enabled():
            import native_packing_bounds

    def test_both_modes_and_cumulative_against_grid_enumeration(self):
        rng=random.Random(143)
        for case in range(8):
            C=(3,2,2)
            items=[tuple(rng.randint(1,3) for _ in range(3)) for _ in range(4)]
            profits=[rng.randint(1,9) for _ in items]
            for rotate in (False,True):
                data=dict(name='grid',m=1,vehicles={0:C},items=dict(enumerate(items)),revenues=dict(enumerate(profits)),allow_rotations=rotate)
                value=brute(items,profits,C,rotate)
                for variant in ('v1','enhanced','enhanced_cumulative','hybrid'):
                    r=solve(data,seconds=3,variant=variant,initial=[])
                    self.assertEqual((r['status'],r['lower_bound'],r['upper_bound']),('OPTIMAL',value,value),(case,rotate,variant))
                    self.assertEqual(validate_packing(prepare_instance(data),r['packing']),value)

    def test_tiny_deadline_keeps_valid_fallback(self):
        data=dict(name='timeout',m=1,vehicles={0:(3,3,3)},items={0:(2,2,2),1:(2,2,2)},revenues={0:8,1:9},allow_rotations=True)
        r=solve(data,seconds=1e-9,initial=[])
        self.assertEqual(r['status'],'TIME_LIMIT');self.assertEqual(r['lower_bound'],0);self.assertGreaterEqual(r['upper_bound'],9)

    def test_invalid_initial_rotation_rejected(self):
        data=dict(name='fixed',m=1,vehicles={0:(3,3,3)},items={0:(1,2,3)},revenues={0:8},allow_rotations=False)
        with self.assertRaises(ValueError):solve(data,initial=[dict(item=0,position=[0,0,0],dimensions=[3,2,1])])

    def test_hybrid_uses_only_certified_scalar_not_auxiliary_rows(self):
        from scipy.sparse import vstack,csr_matrix
        import numpy as np
        from packing_integrated import geometry_model
        data=dict(name='scalar',m=1,vehicles={0:(3,3,3)},items={0:(2,2,2),1:(2,2,2)},revenues={0:8,1:9},allow_rotations=True)
        seen=[]
        def auxiliary(C,items,owners,dims,p,A,b,**kwargs):
            # Valid stronger scalar: these two boxes cannot coexist in a 3-cube.
            # An intentionally impossible auxiliary row must never enter CP-SAT.
            return vstack([A,csr_matrix(np.ones((1,A.shape[1])))],format='csr'),np.r_[b,-1],{'exact_lp_upper':[9,1]}
        def capture(payload,A,b,owners,dims,initial,lower,upper,cumulative=False):
            seen.append((A.shape[0],b.copy(),upper))
            return geometry_model(payload,A,b,owners,dims,initial,lower,upper,cumulative)
        with patch('packing_integrated.strengthen',side_effect=auxiliary),patch('packing_integrated.geometry_model',side_effect=capture):
            r=solve(data,seconds=3,variant='hybrid',initial=[])
        self.assertEqual((r['status'],r['lower_bound'],r['upper_bound']),('OPTIMAL',9,9))
        self.assertTrue(r['stats']['bound_transfer']['improved'])
        self.assertEqual(r['stats']['bound_transfer']['discarded_extra_rows'],1)
        self.assertTrue(all(seen[0][1]>=0))
        self.assertEqual(seen[0][2],9)

    def test_hybrid_unchanged_cap_preserves_v1_model(self):
        data=dict(name='same',m=1,vehicles={0:(3,3,3)},items={0:(2,2,2),1:(2,2,2)},revenues={0:8,1:9},allow_rotations=True)
        def no_improvement(C,items,owners,dims,p,A,b,**kwargs):
            return A,b,{'exact_lp_upper':[17,1]}
        old=solve(data,seconds=3,variant='v1',initial=[])
        with patch('packing_integrated.strengthen',side_effect=no_improvement):
            hybrid=solve(data,seconds=3,variant='hybrid',initial=[])
        self.assertFalse(hybrid['stats']['bound_transfer']['improved'])
        self.assertEqual(hybrid['stats']['rows'],old['stats']['rows'])
        self.assertEqual(hybrid['stats']['model_sha256'],old['stats']['model_sha256'])

    def test_search_bound_transfer_and_wrong_instance_rejection(self):
        data=dict(name='handoff',m=1,vehicles={0:(3,3,3)},items={0:(2,2,2),1:(2,2,2)},revenues={0:8,1:9},allow_rotations=True)
        source=solve(data,seconds=3,variant='enhanced',initial=[])
        r=solve(data,seconds=3,variant='v1',initial=[],_search_bound=source)
        self.assertEqual((r['status'],r['lower_bound'],r['upper_bound']),('OPTIMAL',9,9))
        self.assertEqual(r['stats']['search_bound_transfer']['transferred_upper'],9)
        self.assertEqual(r['initial_lower'],0)
        changed=dict(data,revenues={0:8,1:10})
        with self.assertRaises(ValueError):solve(changed,seconds=3,variant='v1',initial=[],_search_bound=source)

    def test_handoff_deadline_original_start_and_retained_probe_solution(self):
        data=dict(name='clock',m=1,vehicles={0:(3,3,3)},items={0:(2,2,2),1:(2,2,2)},revenues={0:8,1:9},allow_rotations=True)
        initial=[dict(item=0,position=[0,0,0],dimensions=[2,2,2])]
        better=[dict(item=1,position=[0,0,0],dimensions=[2,2,2])]
        start_hash=hashlib.sha256(json.dumps(initial,sort_keys=True).encode()).hexdigest()
        clock=[0.];calls=[]
        def fake_solve(data,**kwargs):
            calls.append(kwargs)
            self.assertEqual(kwargs['initial'],initial)
            if kwargs['variant']=='enhanced':
                self.assertEqual(kwargs['seconds'],3)
                clock[0]=3.25
                result=dict(variant='enhanced',status='TIME_LIMIT',lower_bound=9,upper_bound=10,packing=better,initial_packing_sha256=start_hash)
            else:
                self.assertAlmostEqual(kwargs['seconds'],6.75)
                self.assertEqual(kwargs['_search_bound']['upper_bound'],10)
                clock[0]=10.
                result=dict(variant='v1',status='TIME_LIMIT',lower_bound=8,upper_bound=10,packing=initial,initial_packing_sha256=start_hash)
            kwargs['progress'](dict(event='finished',elapsed=kwargs['seconds'],lower_bound=result['lower_bound'],upper_bound=result['upper_bound']))
            return result
        with patch('packing_integrated.time.perf_counter',side_effect=lambda:clock[0]),patch('packing_integrated.solve',side_effect=fake_solve):
            result=solve_search_handoff(data,seconds=10,probe_seconds=3,initial=initial)
        self.assertEqual(len(calls),2)
        self.assertEqual(result['lower_bound'],9)
        self.assertEqual(result['packing'],better)
        self.assertEqual(result['seconds'],10)
        self.assertEqual(result['events'][-1]['lower_bound'],9)
        self.assertFalse(result['stats']['incumbent_transferred'])

    def test_handoff_stops_on_probe_optimality(self):
        data=dict(name='early',m=1,vehicles={0:(3,3,3)},items={0:(2,2,2),1:(2,2,2)},revenues={0:8,1:9},allow_rotations=True)
        result=solve_search_handoff(data,seconds=3,probe_seconds=1,initial=[])
        self.assertEqual((result['status'],result['lower_bound'],result['upper_bound']),('OPTIMAL',9,9))
        self.assertIsNone(result['stages']['v1'])

if __name__=='__main__':unittest.main()
