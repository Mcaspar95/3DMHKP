import itertools
import random
import unittest
from direct_packing_class import direct_packing_class_oracle
from packing_class_oracle import validate_witness
from test_exact_benders import grid_pack


class PackingClassRotationTests(unittest.TestCase):
    def test_single_box_requires_rotation(self):
        ins={'items':{1:(3,2,1)},'allow_rotations':True}
        status,boxes=direct_packing_class_oracle(ins,[1],(1,3,2))
        self.assertEqual(status,'FEASIBLE');self.assertEqual(boxes[0].dims,(1,3,2))
        self.assertEqual(direct_packing_class_oracle(ins,[1],(1,3,2),allow_rotations=False)[0],'INFEASIBLE')

    def test_identical_boxes_need_mixed_orientations(self):
        ins={'items':dict(enumerate([(2,1,1)]*4,1))}
        status,boxes=direct_packing_class_oracle(ins,ins['items'],(3,3,1),allow_rotations=True)
        self.assertEqual(status,'FEASIBLE')
        self.assertGreater(len({p.dims for p in boxes}),1)
        validate_witness(ins,ins['items'],(3,3,1),boxes,True)
        self.assertEqual(direct_packing_class_oracle(ins,ins['items'],(3,3,1),allow_rotations=False)[0],'INFEASIBLE')

    def test_independent_grid(self):
        rng=random.Random(2601)
        for case in range(160):
            C=(3,3,2)
            dims=[tuple(rng.randint(1,3) for _ in range(3)) for _ in range(rng.randint(1,5))]
            ins={'items':dict(enumerate(dims,1)),'allow_rotations':True}
            expected=grid_pack(dims,C)
            status,boxes=direct_packing_class_oracle(ins,ins['items'],C,time_limit=3)
            self.assertEqual(status,'FEASIBLE' if expected else 'INFEASIBLE',(case,dims))
            if boxes:validate_witness(ins,ins['items'],C,boxes,True)

    def test_repeated_multisets_and_relabeling(self):
        types=[(1,1,1),(1,2,1),(2,2,1)]
        rng=random.Random(91)
        for counts in itertools.product(range(4),repeat=3):
            dims=[d for d,k in zip(types,counts) for _ in range(k)]
            expected=grid_pack(dims,(3,3,1))
            rng.shuffle(dims)
            ins={'items':dict(enumerate(dims,1))}
            status,boxes=direct_packing_class_oracle(ins,ins['items'],(3,3,1),allow_rotations=True,time_limit=3)
            self.assertEqual(status,'FEASIBLE' if expected else 'INFEASIBLE',counts)
            if boxes:validate_witness(ins,ins['items'],(3,3,1),boxes,True)

    def test_forced_orientation_nonrobot(self):
        from visualize_robot_counterexample import BOXES,CONTAINER
        ins={'items':{i:d for i,(d,p) in enumerate(BOXES,1)}}
        status,boxes=direct_packing_class_oracle(ins,ins['items'],CONTAINER,allow_rotations=True,time_limit=10)
        self.assertEqual(status,'FEASIBLE');validate_witness(ins,ins['items'],CONTAINER,boxes,True)

    def test_timeout_is_unknown(self):
        ins={'items':{i:(4,6,9) for i in range(14)}}
        self.assertEqual(direct_packing_class_oracle(ins,ins['items'],(29,18,12),allow_rotations=True,time_limit=1e-8)[0],'UNKNOWN')

    def test_exact_solver_rotation_backend(self):
        from test_exact_benders import instance
        from exact_benders import exact_benders
        ins=instance([(2,1,1)]*4,container=(3,3,1))
        ins['gamma']=0;ins['costs']={k:0 for k in ins['costs']}
        result=exact_benders(ins,time_limit=5,workers=1,use_bks=False,
                             allow_rotations=True,packing_backend='packing_class_direct')
        self.assertEqual(result.solver_status,'OPTIMAL');self.assertEqual(result.objective,40)

if __name__=='__main__':unittest.main()
