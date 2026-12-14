"""GPU tests for raw geometric scoring, constraint tournaments and evolution."""
import copy
import math
import random
import unittest
from pathlib import Path
import mlx.core as mx
from instance_io import load_instance
from metaheuristics import validate_solution
from mlx_ga import (better, evaluate_population, rank_population, tournament, mlx_genetic_algorithm,
                    mutation_rates, swap_positions, replace_box)

class MLXGATests(unittest.TestCase):
    def setUp(self):
        self.instance=load_instance(Path(__file__).with_name('instances')/'BL9.json')

    def test_feasibility_first_ranking_and_tournaments(self):
        revenue=mx.array([1000., 3., 8., 9999., 1.])
        violation=mx.array([.2, 0., 0., .4, .2])
        self.assertEqual(rank_population(mx,revenue,violation).tolist(),[2,1,0,4,3])
        contestants=mx.array([[0,1],[1,2],[3,0],[4,0]])
        self.assertEqual(tournament(mx,revenue,violation,contestants).tolist(),[1,2,0,4])
        self.assertFalse(bool(better(mx,revenue[0],violation[0],revenue[4],violation[4]).item()))

    def test_pair_boundary_and_inactive_boxes(self):
        positions=mx.array([[[0,0,0],[1,0,0]],[[0,0,0],[0,0,0]],
                            [[0,0,0],[0,0,0]],[[-1,0,0],[0,0,0]]],dtype=mx.float32)
        assignment=mx.array([[1,1],[1,2],[0,0],[1,0]])
        dimensions=mx.full((4,2,3),2.)
        scores=evaluate_population(mx,positions,assignment,dimensions,mx.array([10.,20.]),
                                   mx.array([[4.,4.,4.],[4.,4.,4.]]),mx.array([1.,1.]),mx.array(10.))
        self.assertEqual(scores[0].tolist(),[30,30,0,10])
        self.assertEqual(scores[2].tolist(),[.5,0,0,0])
        self.assertEqual(scores[3].tolist(),[0,0,0,.5])

    def test_random_scores_match_independent_scalar_geometry(self):
        rng=random.Random(4);p,n=11,5
        positions=[[[rng.randrange(-3,11) for _ in range(3)] for _ in range(n)] for _ in range(p)]
        dims=[[[rng.randrange(1,5) for _ in range(3)] for _ in range(n)] for _ in range(p)]
        assignment=[[rng.randrange(3) for _ in range(n)] for _ in range(p)]
        containers=[[8,9,10],[7,8,9]];weights=[1,2,3,4,5];revenues=[3,7,9,4,6];cap=6
        gpu=evaluate_population(mx,mx.array(positions,dtype=mx.float32),mx.array(assignment),
              mx.array(dims,dtype=mx.float32),mx.array(revenues),mx.array(containers),mx.array(weights),mx.array(cap))
        actual=[s.tolist() for s in gpu]
        for b in range(p):
            rev=over=boundary=0.;loads=[0,0]
            for i in range(n):
                v=assignment[b][i]
                if not v:continue
                rev+=revenues[i];loads[v-1]+=weights[i]
                inside=math.prod(max(0,min(positions[b][i][a]+dims[b][i][a],containers[v-1][a])-max(positions[b][i][a],0)) for a in range(3))
                boundary+=1-inside/math.prod(dims[b][i])
                for j in range(i):
                    if assignment[b][j]!=v:continue
                    intersection=math.prod(max(0,min(positions[b][i][a]+dims[b][i][a],positions[b][j][a]+dims[b][j][a])-max(positions[b][i][a],positions[b][j][a])) for a in range(3))
                    over+=intersection/min(math.prod(dims[b][i]),math.prod(dims[b][j]))
            capacity=sum(max(0,w-cap)/cap for w in loads)
            expected=[rev,over+boundary+capacity,over,boundary,capacity]
            for field,value in enumerate(expected):self.assertAlmostEqual(actual[field][b],value,places=5)

    def test_evolution_reproducible_with_optional_elites(self):
        snapshots=[]
        kwargs=dict(population_size=16,generations=20,progress_interval=5,seed=9,capture_population=True,elite_fraction=.25)
        result=mlx_genetic_algorithm(self.instance,progress_callback=snapshots.append,**kwargs)
        repeated=mlx_genetic_algorithm(self.instance,**kwargs)
        self.assertEqual(result.packing,repeated.packing)
        self.assertEqual(result.objective,repeated.objective)
        self.assertEqual([s.objective for s in snapshots],sorted(s.objective for s in snapshots))
        for s in [*snapshots,result]:
            self.assertEqual(len(s.population_members),16)
            self.assertTrue(s.is_feasible)
            validate_solution(self.instance,s)
            self.assertEqual(s.objective,max(m.objective for m in s.population_members if m.is_feasible))
            for member in s.population_members:
                self.assertEqual(member.is_feasible,member.constraint_violation==0)
                if member.is_feasible:validate_solution(self.instance,member)
        self.assertEqual(result.initial_feasible_revenue,snapshots[0].objective)

    def test_unavoidable_infeasibility_is_reported_without_repair(self):
        instance=copy.deepcopy(self.instance)
        instance['vehicles']={1:(1,1,1)}
        result=mlx_genetic_algorithm(instance,population_size=8,generations=5,allow_unassigned=False,seed=1)
        self.assertFalse(result.is_feasible)
        self.assertGreater(result.constraint_violation,0)
        self.assertEqual(len(result.served),len(instance['items']))
        self.assertTrue(all(v==1 for v in result.assignment))

    def test_multiple_trucks_weights_and_no_immigrants(self):
        instance=copy.deepcopy(self.instance);instance['m']=2;instance['vehicles'][2]=instance['vehicles'][1]
        instance['weights']={i:2 for i in instance['items']};instance['weight_capacity']=6
        result=mlx_genetic_algorithm(instance,population_size=8,generations=5,immigrant_fraction=0,seed=3)
        self.assertTrue(result.is_feasible);validate_solution(instance,result)
        self.assertEqual(set(result.packing),{1,2})

    def test_zero_elites_random_initialization_and_final_only_archive(self):
        from unittest.mock import patch
        import mlx_ga
        instance=copy.deepcopy(self.instance)
        instance['items']={1:(1,1,1),2:(1,1,1)}
        instance['revenues']={1:10,2:20};instance['n']=2
        positions=mx.array([[[0.,0.,0.],[2.,0.,0.]]]*4)
        assignment=mx.array([[1,1],[1,0],[0,1],[0,0]])
        orientation=mx.zeros((4,2),dtype=mx.int32)
        def kernels(*args):
            self.assertEqual(args[8],0)  # No mandatory elite slot.
            def score(p,a,o):
                return evaluate_population(mx,p,a,mx.ones((p.shape[0],2,3)),
                    mx.array([10.,20.]),mx.array([[28.,18.,12.]]),mx.array([0.,0.]),mx.array(1.))
            def advance(p,a,o,s,k):
                return p,mx.zeros_like(a),o,s,k
            def immigrants(k,count):
                return positions,assignment,orientation,mx.full((4,),.05)
            return score,advance,immigrants
        snapshots=[]
        with patch.object(mlx_ga,'_kernels',side_effect=kernels):
            result=mlx_genetic_algorithm(instance,population_size=4,generations=2,
                progress_interval=1,capture_population=True,progress_callback=snapshots.append)
        self.assertEqual([s.assignment for s in snapshots[0].population_members],
                         [tuple(a) for a in assignment.tolist()])
        self.assertEqual([s.objective for s in snapshots],[30,0,0])
        self.assertEqual(result.objective,30)
        self.assertTrue(all(s.objective==0 for s in result.population_members))

    def test_zero_profit_single_box_population(self):
        instance=copy.deepcopy(self.instance)
        instance['items']={1:(2,2,2)};instance['revenues']={1:0};instance['n']=1
        result=mlx_genetic_algorithm(instance,population_size=4,generations=3,
                                     seed=4,capture_population=True)
        self.assertTrue(result.is_feasible)
        self.assertEqual(result.objective,0)
        validate_solution(instance,result)

    def test_selected_and_excluded_budgets_are_independent(self):
        assignments=mx.array([[1]*8+[0]*52,[0]*60,[1]*60])
        rate=mutation_rates(mx,assignments,1.,.25)
        self.assertAlmostEqual(float(mx.sum(rate[0,:8]).item()),1.)
        self.assertAlmostEqual(float(mx.sum(rate[0,8:]).item()),.25)
        self.assertAlmostEqual(float(mx.sum(rate[1]).item()),.25,places=6)
        self.assertAlmostEqual(float(mx.sum(rate[2]).item()),1.,places=6)
        self.assertTrue(bool(mx.all(mutation_rates(mx,assignments,0.,0.)==0).item()))

    def test_swap_exchanges_selected_slots_and_skips_ineligible(self):
        positions=mx.array([[[1.,2.,3.],[9.,8.,7.],[30.,30.,30.]]]*2)
        assignments=mx.array([[1,2,0],[1,0,0]])
        pos,a=swap_positions(mx,positions,assignments,mx.random.key(7),1.)
        self.assertEqual(pos[0].tolist(),[[9.,8.,7.],[1.,2.,3.],[30.,30.,30.]])
        self.assertEqual(a[0].tolist(),[2,1,0])
        self.assertEqual(pos[1].tolist(),positions[1].tolist())
        self.assertEqual(a[1].tolist(),assignments[1].tolist())
        pos,a=swap_positions(mx,positions,assignments,mx.random.key(7),0.)
        self.assertEqual(pos.tolist(),positions.tolist())
        self.assertEqual(a.tolist(),assignments.tolist())

    def test_replacement_reuses_slot_and_preserves_selected_count(self):
        positions=mx.array([[[1.,2.,3.],[9.,8.,7.]]]*3)
        assignments=mx.array([[2,0],[1,1],[0,0]])
        pos,a=replace_box(mx,positions,assignments,mx.random.key(7),1.)
        self.assertEqual(a.tolist(),[[0,2],[1,1],[0,0]])
        self.assertEqual(pos[0,1].tolist(),[1.,2.,3.])
        self.assertEqual(pos[1:].tolist(),positions[1:].tolist())
        self.assertEqual(mx.sum(a>0,axis=1).tolist(),mx.sum(assignments>0,axis=1).tolist())
        pos,a=replace_box(mx,positions,assignments,mx.random.key(7),0.)
        self.assertEqual(a.tolist(),assignments.tolist())
        self.assertEqual(pos.tolist(),positions.tolist())

    def test_new_move_parameter_validation(self):
        for kwargs in [dict(excluded_mutations=-1),dict(swap_probability=1.1),
                       dict(replacement_probability=float('nan'))]:
            with self.assertRaises(ValueError):mlx_genetic_algorithm(self.instance,**kwargs)
        result=mlx_genetic_algorithm(self.instance,population_size=8,generations=3,
            expected_mutations=0,excluded_mutations=0,swap_probability=1,
            replacement_probability=1,allow_unassigned=False,seed=1,capture_population=True)
        for member in result.population_members:
            self.assertTrue(all(v>0 for v in member.assignment))

    def test_stop_and_input_validation(self):
        result=mlx_genetic_algorithm(self.instance,population_size=8,generations=100,stop_callback=lambda:True)
        self.assertEqual(result.search_steps,0)
        for kwargs in [dict(population_size=3),dict(tournament_size=1),dict(mutation_scale=0),
                       dict(expected_mutations=float('nan')),dict(elite_fraction=.9,immigrant_fraction=.2)]:
            with self.assertRaises(ValueError):mlx_genetic_algorithm(self.instance,**kwargs)
        instance=copy.deepcopy(self.instance);instance['gamma']=1
        with self.assertRaisesRegex(ValueError,'Travel multiplier'):mlx_genetic_algorithm(instance)

if __name__=='__main__':unittest.main()
