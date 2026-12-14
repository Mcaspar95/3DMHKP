import importlib.util
import copy
import math
import pathlib
import random
import unittest
from unittest.mock import patch

from metaheuristics import (Candidate, Decoder, Placement, genetic_algorithm,
                            _cooperative_neighbor, _initial_candidate,
                            simulated_annealing, tabu_search, validate_solution)
from instance_io import DEFAULT_INSTANCE_PATH, load_instance
from compare_knapsack_heuristics import (_last_ga_packing,
                                         historical_genetic_algorithm,
                                         _write_problem)
from convert_bl_pl_instances import SOURCE_NAMES, convert, parse_classic
from historical_hybrid import historical_hybrid_ga
from anchor_sa import (AnchorDecoder, _constructive_state,
                       anchor_repair_simulated_annealing)
from native_decoder import BACKEND as NATIVE_BACKEND


def demo_instance():
    path = pathlib.Path(__file__).with_name("3dkp_cvrp.py")
    spec = importlib.util.spec_from_file_location("model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_trickpack_first10_instance(m=2)


class MetaheuristicTests(unittest.TestCase):
    @staticmethod
    def two_item_instance(container=(2, 2, 2), weights=None, capacity=None):
        instance = {
            "n": 2, "m": 1, "gamma": 0.0,
            "coords": {0: (0, 0), 1: (1, 0), 2: (2, 0)},
            "vehicles": {1: container},
            "items": {1: (2, 2, 2), 2: (2, 2, 2)},
            "revenues": {1: 1.0, 2: 10.0},
            "costs": {(i, j): 0.0 for i in range(3) for j in range(3) if i != j},
            "weights": weights or {},
            "weight_capacity": capacity,
        }
        return instance

    def assert_penalized_sa_solution(self, instance, solution):
        self.assertIsNotNone(solution.is_feasible)
        self.assertEqual(solution.is_feasible, solution.constraint_violation <= 1e-9)
        coefficient = 1.1 * max(instance["revenues"][i] / math.prod(d)
                                for i, d in instance["items"].items())
        penalty = coefficient * (solution.overlap_violation + solution.boundary_violation)
        penalty += 1.1 * sum(instance["revenues"].values()) * solution.capacity_violation
        self.assertAlmostEqual(solution.objective,
                               solution.revenue - solution.travel_cost - penalty)
        if solution.is_feasible:
            validate_solution(instance, solution)

    def test_bundled_json_instance(self):
        instance = load_instance(DEFAULT_INSTANCE_PATH, m=3, gamma=2.0)
        self.assertEqual(instance["n"], 11)
        self.assertEqual(instance["vehicles"][3], (29, 18, 12))
        self.assertAlmostEqual(instance["costs"][(0, 1)], 2.0 * 13.892443989449804)

    def test_legacy_c_problem_format(self):
        import tempfile

        instance = self.two_item_instance(container=(4, 2, 2))
        with tempfile.TemporaryDirectory() as directory:
            target = pathlib.Path(directory) / "prob"
            _write_problem(target, instance, (1, 2), (4, 2, 2))
            self.assertEqual(
                target.read_text().splitlines()[:6],
                ["[Problem]", "C=4,2,2", "N=2", "[Pieces]",
                 "1=2,2,2", "2=2,2,2"],
            )

    def test_historical_ga_output_parser_uses_last_best_packing(self):
        output = """   1.    1 = (  2,  3,  4) at (  0,  0,  0)
Gen.   0: Avg=     1.00  Opt=     1 [     1]
   1.    2 = (  4,  3,  2) at (  1,  2,  3)
Gen. 100: Avg=     2.00  Opt=     2 [     2]
"""
        self.assertEqual(
            _last_ga_packing(output, [10, 20]),
            [Placement(20, (1, 2, 3), (4, 3, 2))],
        )

    def test_historical_ga_rejects_unsupported_problem_types(self):
        instance = self.two_item_instance()
        instance["gamma"] = 1.0
        with self.assertRaisesRegex(ValueError, "pure 3DKP"):
            historical_genetic_algorithm(instance, time_limit=0.01)
        instance["gamma"] = 0.0
        instance["m"] = 2
        instance["vehicles"][2] = instance["vehicles"][1]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            historical_genetic_algorithm(instance, time_limit=0.01)

    def test_historical_ga_enforces_weight_capacity(self):
        instance = self.two_item_instance(
            container=(4, 2, 2), weights={1: 6.0, 2: 4.0}, capacity=4.0)
        solution = historical_genetic_algorithm(
            instance, seed=4, time_limit=0.01, population_size=12)
        validate_solution(instance, solution)
        self.assertLessEqual(sum(instance["weights"][i] for i in solution.served), 4.0)
        self.assertNotIn(1, solution.served)

    def test_historical_hybrid_returns_weight_feasible_fleet(self):
        instance = self.two_item_instance(
            container=(2, 2, 2), weights={1: 4.0, 2: 4.0}, capacity=4.0)
        instance["m"] = 2
        instance["vehicles"][2] = instance["vehicles"][1]
        solution = historical_hybrid_ga(
            instance, master_iterations=0, local_search_seconds=0.01,
            population_size=12, seed=5)
        validate_solution(instance, solution)
        self.assertEqual(solution.revenue, 11.0)
        self.assertIsNotNone(solution.temperature)

    def test_historical_hybrid_validates_annealing_parameters(self):
        instance = self.two_item_instance()
        with self.assertRaisesRegex(ValueError, "temperature"):
            historical_hybrid_ga(instance, initial_temperature=-1)
        with self.assertRaisesRegex(ValueError, "cooling"):
            historical_hybrid_ga(instance, cooling_rate=0)

    def test_classic_bl_pl_conversion(self):
        directory = pathlib.Path(__file__).with_name("instances")
        expected = {
            "BL9": ((28, 18, 12), 9, 5799),
            "BL20": ((50, 30, 30), 20, 45259),
            "BL25": ((10, 50, 10), 25, 4586),
            "BL40": ((50, 30, 30), 40, 45331),
            "PL23": ((40, 20, 20), 23, 212),
            "PL50": ((30, 30, 30), 50, 406),
        }
        for name in SOURCE_NAMES:
            container, pieces, revenues = parse_classic(directory / name)
            self.assertEqual((container, len(pieces), sum(revenues.values())), expected[name])
            converted = convert(directory / name)
            self.assertEqual(converted["gamma"], 0.0)
            self.assertNotIn("weights", converted)
            self.assertEqual(converted["containers"]["1"], list(container))

    def test_e_n51_reference_routes_are_packable_and_cost_521(self):
        path = pathlib.Path(__file__).with_name("instances") / "TRP" / "E-n51-30.json"
        instance = load_instance(path)
        routes = instance["reference_routes"]
        customers = [customer for route in routes for customer in route[1:-1]]
        self.assertEqual(sorted(customers), list(range(1, 51)))
        self.assertEqual(
            sum(instance["costs"][(a, b)] for route in routes
                for a, b in zip(route, route[1:])),
            521,
        )
        assignment = [0] * 50
        for vehicle, route in enumerate(routes, 1):
            for customer in route[1:-1]:
                assignment[customer - 1] = vehicle
        candidate = Candidate(tuple(assignment), tuple(i - 1 for i in customers))
        solution = Decoder(instance).decode(candidate)
        validate_solution(instance, solution)
        self.assertEqual(solution.served, list(range(1, 51)))
        self.assertEqual(list(solution.routes.values()), routes)
        self.assertEqual(instance["vehicles"][1], (30, 18, 12))
        self.assertEqual(
            [sum(instance["weights"][i] for i in route[1:-1]) for route in routes],
            [160, 159, 149, 152, 157],
        )
        for route in routes:
            ranked = sorted(route[1:-1], key=lambda i: (-instance["weights"][i], i))
            volumes = [math.prod(instance["items"][i]) for i in ranked]
            self.assertEqual(volumes, sorted(volumes, reverse=True))

    def test_route_polishing_never_worsens_a_route(self):
        instance = load_instance(DEFAULT_INSTANCE_PATH)
        decoder = Decoder(instance)
        route = [0, 3, 1, 4, 2, 0]
        polished = decoder._two_opt(route)
        self.assertLessEqual(decoder._route_cost(polished), decoder._route_cost(route))

    @unittest.skipIf(NATIVE_BACKEND is None, "native C backend unavailable")
    def test_native_two_opt_matches_python(self):
        instance = load_instance(DEFAULT_INSTANCE_PATH)
        route = [0, 3, 1, 4, 2, 0]
        native = Decoder(instance)
        python = Decoder(instance)
        python._native = None
        self.assertEqual(native._two_opt(route), python._two_opt(route))

    @unittest.skipIf(NATIVE_BACKEND is None, "native C backend unavailable")
    def test_native_greedy_full_pool_matches_python_revenue(self):
        path = pathlib.Path(__file__).with_name("instances") / "Mohanty-instances" / "instance16.json"
        instance = load_instance(path)
        native = Decoder(instance)
        python = Decoder(instance)
        python._native = None
        for container in instance["vehicles"].values():
            native_packing = native._solve_knapsack(instance["items"], container)
            python_packing = python._solve_knapsack(instance["items"], container)
            self.assertEqual(
                sum(instance["revenues"][p.customer] for p in native_packing),
                sum(instance["revenues"][p.customer] for p in python_packing),
            )

    def test_mohanty_16_single_container_variants(self):
        directory = pathlib.Path(__file__).with_name("instances") / "Mohanty-instances"
        original = load_instance(directory / "instance16.json", gamma=0.0)
        expected_containers = [original["vehicles"][i] for i in range(1, 4)]
        variants = [load_instance(directory / f"instance16{suffix}.json")
                    for suffix in "abc"]
        for variant, container in zip(variants, expected_containers):
            self.assertEqual(variant["m"], 1)
            self.assertEqual(variant["gamma"], 0.0)
            self.assertEqual(variant["vehicles"], {1: container})
            self.assertEqual(variant["items"], original["items"])
            self.assertEqual(variant["revenues"], original["revenues"])
            self.assertEqual(variant["weights"], original["weights"])
            self.assertEqual(variant["weight_capacity"], original["weight_capacity"])

    def test_zero_travel_multiplier_skips_heuristic_routing(self):
        instance = load_instance(DEFAULT_INSTANCE_PATH, m=3, gamma=0.0)
        decoder = Decoder(instance)
        decoder._two_opt = lambda _route: self.fail("2-opt must be disabled when gamma is zero")
        candidate = Candidate((1,) * instance["n"], tuple(range(instance["n"])))
        solution = decoder.decode(candidate)
        validate_solution(instance, solution)
        self.assertEqual(solution.travel_cost, 0.0)
        self.assertEqual(solution.objective, solution.revenue)

    def test_sa_does_not_cool_when_100_transition_objective_is_flat(self):
        instance = copy.deepcopy(demo_instance())
        instance["revenues"] = {i: 0.0 for i in instance["revenues"]}
        solution = simulated_annealing(
            instance, iterations=200, initial_temperature=10.0,
            cooling_rate=0.5, seed=7,
        )
        self.assertEqual(solution.temperature, 10.0)

    def test_sa_accepts_live_temperature_updates(self):
        updates = iter((3.25,))
        solution = simulated_annealing(
            demo_instance(), iterations=1, initial_temperature=10.0,
            cooling_rate=1.0, seed=8,
            temperature_control=lambda: next(updates, None),
        )
        self.assertEqual(solution.temperature, 3.25)

    def test_population_sa_reports_population_and_cooperative_transitions(self):
        instance = demo_instance()
        solution = simulated_annealing(
            instance, iterations=3, population_size=5,
            cotrans_probability=1.0, cooling_rate=1.0, seed=11,
        )
        self.assert_penalized_sa_solution(instance, solution)
        self.assertEqual(solution.search_steps, 3)
        self.assertGreaterEqual(solution.population_unique, 1)
        self.assertLessEqual(solution.population_unique, 5)
        self.assertIsNotNone(solution.population_served_range)
        self.assertIsNotNone(solution.population_average_objective)

    def test_population_sa_validates_parameters(self):
        with self.assertRaises(ValueError):
            simulated_annealing(demo_instance(), iterations=0, population_size=1)
        with self.assertRaises(ValueError):
            simulated_annealing(demo_instance(), iterations=0, cotrans_probability=1.01)
        with self.assertRaises(ValueError):
            simulated_annealing(demo_instance(), iterations=0, cooperative_interval=0)
        with self.assertRaises(ValueError):
            simulated_annealing(demo_instance(), iterations=0, parallel_workers=-1)
        with self.assertRaises(ValueError):
            simulated_annealing(demo_instance(), iterations=0,
                                absolute_relaxation_steps=-1)
        with self.assertRaises(ValueError):
            simulated_annealing(demo_instance(), iterations=0,
                                absolute_backend="quantum")

    def test_population_sa_parallel_rounds(self):
        instance = demo_instance()
        solution = simulated_annealing(
            instance, iterations=2, population_size=4, cooperative_interval=1,
            parallel_workers=2, cotrans_probability=0.5, seed=12,
        )
        self.assert_penalized_sa_solution(instance, solution)
        self.assertEqual(solution.search_steps, 2)
        self.assertIsNotNone(solution.population_average_objective)

    def test_vehicle_knapsack_selects_profit_instead_of_truncating_by_order(self):
        instance = self.two_item_instance()
        candidate = Candidate((1, 1), (0, 1))  # Low-profit item is first.
        solution = Decoder(instance).decode(candidate)
        validate_solution(instance, solution)
        self.assertEqual(solution.served, [2])
        self.assertEqual(solution.revenue, 10.0)

    def test_deadline_decode_returns_feasible_seed_without_caching_timeout(self):
        instance = self.two_item_instance()
        decoder = Decoder(instance)
        candidate = Candidate((1, 1), (0, 1))
        with patch('metaheuristics.time.monotonic', return_value=1.):
            result = decoder.decode(candidate, deadline=.5)
        validate_solution(instance, result)
        self.assertEqual(result.revenue, 10.)
        self.assertNotIn(candidate, decoder._cache)
        self.assertFalse(decoder._knapsack_cache)
        decoder.decode(candidate)
        self.assertIn(candidate, decoder._cache)
        self.assertTrue(decoder._knapsack_cache)

    def test_vehicle_knapsack_enforces_weight_during_subset_selection(self):
        instance = self.two_item_instance(
            container=(4, 2, 2), weights={1: 6.0, 2: 4.0}, capacity=4.0,
        )
        candidate = Candidate((1, 1), (0, 1))
        solution = Decoder(instance).decode(candidate)
        validate_solution(instance, solution)
        self.assertEqual(solution.served, [2])

    def test_knapsack_cache_reuses_equivalent_item_types(self):
        instance = self.two_item_instance(container=(4, 2, 2))
        instance["n"] = 4
        instance["items"].update({3: (2, 2, 2), 4: (2, 2, 2)})
        instance["revenues"] = {i: 10.0 for i in range(1, 5)}
        instance["coords"].update({3: (3, 0), 4: (4, 0)})
        instance["costs"] = {(i, j): 0.0 for i in range(5) for j in range(5) if i != j}
        decoder = Decoder(instance)
        first = decoder._solve_knapsack((1, 2), instance["vehicles"][1])
        cache_entries = len(decoder._knapsack_cache)
        second = decoder._solve_knapsack((3, 4), instance["vehicles"][1])
        self.assertEqual(len(decoder._knapsack_cache), cache_entries)
        self.assertEqual({p.customer for p in first}, {1, 2})
        self.assertEqual({p.customer for p in second}, {3, 4})

    def test_sequence_triple_is_searchable_and_cached_by_layout(self):
        instance = self.two_item_instance(container=(4, 2, 2))
        decoder = Decoder(instance)
        orientations = (0, 0)
        along_x = (((0, 1), (0, 1), (1, 0), orientations),)
        along_z = (((0, 1), (0, 1), (0, 1), orientations),)
        x_candidate = Candidate((1, 1), (0, 1), along_x)
        z_candidate = Candidate((1, 1), (0, 1), along_z)
        x_solution = decoder.decode(x_candidate)
        z_solution = decoder.decode(z_candidate)
        validate_solution(instance, x_solution)
        validate_solution(instance, z_solution)
        self.assertEqual(x_solution.revenue, 11.0)
        self.assertEqual(z_solution.revenue, 1.0)
        self.assertIn(x_candidate, decoder._cache)
        self.assertIn(z_candidate, decoder._cache)

    def test_cooperative_transition_imports_sequence_triple_context(self):
        instance = self.two_item_instance(container=(4, 2, 2))
        decoder = Decoder(instance)
        orientations = (0, 0)
        recipient = Candidate(
            (1, 1), (0, 1), (((0, 1), (0, 1), (0, 1), orientations),))
        peer = Candidate(
            (1, 1), (0, 1), (((0, 1), (0, 1), (1, 0), orientations),))

        class SelectSecondBox:
            @staticmethod
            def randrange(_stop):
                return 1

        cooperative = _cooperative_neighbor(
            recipient, peer, set(decoder.decode(peer).served), decoder,
            SelectSecondBox(),
        )
        self.assertNotEqual(cooperative.packing_genome, recipient.packing_genome)
        solution = decoder.decode(cooperative)
        validate_solution(instance, solution)
        self.assertEqual(solution.revenue, 11.0)

    def test_native_sequence_triple_matches_python(self):
        instance = demo_instance()
        rng = random.Random(19)
        native = Decoder(instance)
        candidate = _initial_candidate(native, rng)
        native_solution = native.decode(candidate)
        python = Decoder(instance)
        python._native = None
        python_solution = python.decode(candidate)
        self.assertEqual(native_solution.objective, python_solution.objective)
        self.assertEqual(native_solution.packing, python_solution.packing)

    @unittest.skipIf(NATIVE_BACKEND is None, "native C backend unavailable")
    def test_absolute_relaxation_returns_feasible_packing(self):
        instance = demo_instance()
        decoder = Decoder(instance, absolute_relaxation_steps=10)
        candidate = _initial_candidate(decoder, random.Random(23))
        solution = decoder.decode(candidate)
        validate_solution(instance, solution)

    def test_decode_many_batches_population_relaxation_once(self):
        instance = demo_instance()
        decoder = Decoder(instance, absolute_relaxation_steps=3,
                          absolute_backend="native")
        candidates = [_initial_candidate(decoder, random.Random(seed))
                      for seed in range(4)]
        calls = []

        def fake_relax(positions, dimensions, profits, containers, active,
                       iterations):
            calls.append((len(positions), len(positions[0]), iterations))
            return positions

        decoder._mlx_relax = fake_relax
        solutions = decoder.decode_many(candidates)
        self.assertEqual(calls, [(4 * instance["m"], instance["n"], 3)])
        self.assertEqual(len(solutions), 4)
        for solution in solutions:
            validate_solution(instance, solution)

    def test_algorithms_return_valid_or_explicitly_penalized_solutions(self):
        instance = demo_instance()
        algorithms = (
            lambda: genetic_algorithm(instance, population_size=12, generations=4, seed=1),
            lambda: simulated_annealing(instance, iterations=80, seed=2),
            lambda: tabu_search(instance, iterations=8, neighborhood_size=10, seed=3),
        )
        for solve in algorithms:
            solution = solve()
            if solution.is_feasible is not None:
                self.assert_penalized_sa_solution(instance, solution)
            else:
                validate_solution(instance, solution)
                self.assertGreaterEqual(solution.objective, 0)
            self.assertEqual(solution.served, sorted(set(solution.served)))

    def test_python_solvers_honor_stop_callback(self):
        instance = demo_instance()
        ga = genetic_algorithm(instance, generations=100, population_size=8,
                               stop_callback=lambda: True, seed=1)
        sa = simulated_annealing(instance, iterations=100, population_size=4,
                                 stop_callback=lambda: True, seed=2)
        tabu = tabu_search(instance, iterations=100, neighborhood_size=4,
                           stop_callback=lambda: True, seed=3)
        self.assertEqual((ga.search_steps, sa.search_steps, tabu.search_steps), (0, 0, 0))

    def test_anchor_repair_sa_has_searchable_constructive_seed(self):
        instance = load_instance(pathlib.Path(__file__).with_name("instances") / "BL9.json")
        decoder = AnchorDecoder(instance)
        state = _constructive_state(decoder, random.Random(1))
        seeded = decoder.decode(state)
        self.assertEqual(seeded.revenue, 5799.0)
        solution = anchor_repair_simulated_annealing(
            instance, iterations=5, population_size=4, cooperative_interval=2,
            seed=2, constructive_seed=True)
        validate_solution(instance, solution)
        self.assertGreaterEqual(solution.revenue, seeded.revenue)
        self.assertEqual(solution.absolute_backend, "historical-anchor")
        self.assertIsNotNone(solution.population_average_objective)

    def test_anchor_repair_sa_defaults_to_random_initialization(self):
        instance = self.two_item_instance()
        kwargs = dict(iterations=0, population_size=4, seed=2,
                      capture_population=True)
        with patch("anchor_sa._constructive_state",
                   side_effect=AssertionError("unexpected constructive seed")), \
             patch.object(Decoder, "_solve_knapsack",
                          side_effect=AssertionError("unexpected baseline packing")):
            solution = anchor_repair_simulated_annealing(instance, **kwargs)
            explicit = anchor_repair_simulated_annealing(
                instance, constructive_seed=False, **kwargs)
        self.assertEqual(solution, explicit)
        self.assertEqual(len(solution.population_members), 4)
        self.assertEqual(solution.search_steps, 0)
        self.assertEqual(solution.objective,
                         max(s.objective for s in solution.population_members))
        for member in solution.population_members:
            validate_solution(instance, member)

    def test_anchor_repair_sa_validates_temperature(self):
        with self.assertRaisesRegex(ValueError, "temperature"):
            anchor_repair_simulated_annealing(
                self.two_item_instance(), initial_temperature=-1)


if __name__ == "__main__":
    unittest.main()
