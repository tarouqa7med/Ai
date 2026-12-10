import unittest
from types import SimpleNamespace

from ev_routing.gui import (
    RoutingWindow,
    _point_along_path,
    _route_segment_path,
    _visible_performance_points,
)
from ev_routing.Algorithms import (
    GeneticConfig,
    genetic_search,
    greedy_solution,
    memetic_search,
)
from ev_routing.models import (
    ChargingStation,
    DeliveryNode,
    Depot,
    RoutingProblem,
    Solution,
    Vehicle,
)
from ev_routing.sample_data import (
    ALL_DELIVERIES,
    CHARGING_STATIONS,
    DELIVERIES,
    MAX_CUSTOMERS,
    SAMPLE_PROBLEM,
    make_sample_problem,
)
from ev_routing.solver import evaluate_solution


class RoutingTests(unittest.TestCase):
    def test_performance_curve_reveals_points_with_map_progress(self) -> None:
        history = {0: 100.0, 1: 80.0, 2: 60.0}

        self.assertEqual(
            _visible_performance_points(history, 0.0),
            [(0.0, 100.0)],
        )
        self.assertEqual(
            _visible_performance_points(history, 0.25),
            [(0.0, 100.0), (0.5, 90.0)],
        )
        self.assertEqual(
            _visible_performance_points(history, 1.0),
            [(0.0, 100.0), (1.0, 80.0), (2.0, 60.0)],
        )

    def test_performance_progress_uses_matching_comparison_map(self) -> None:
        window = RoutingWindow.__new__(RoutingWindow)
        window._comparison_entries = [
            ("Greedy baseline", (), ()),
            ("Genetic algorithm", (), ()),
            ("Memetic algorithm", (), ()),
        ]
        window.draw_performance_chart = lambda: None

        window._update_performance_progress([0.2, 0.5, 0.8])

        self.assertEqual(
            window._performance_progress,
            {
                "Greedy baseline": 0.2,
                "Genetic algorithm": 0.5,
                "Memetic algorithm": 0.8,
            },
        )

    def test_control_scroll_zooms_comparison_maps_around_pointer(self) -> None:
        window = RoutingWindow.__new__(RoutingWindow)
        window._comparison_entries = [("Greedy", (), ()), ("Genetic", (), ())]
        window.map_zoom = 1.0
        window.map_offset_x = 0.0
        window.map_offset_y = 0.0
        window.draw_problem = lambda: None

        result = window.zoom_map(SimpleNamespace(delta=120, num=0, x=300, y=200))

        self.assertEqual(result, "break")
        self.assertEqual(window.map_zoom, 1.1)
        self.assertAlmostEqual(window.map_offset_x, -30.0)
        self.assertAlmostEqual(window.map_offset_y, -20.0)

    def test_control_scroll_zooms_comparison_maps_with_linux_wheel_buttons(self) -> None:
        window = RoutingWindow.__new__(RoutingWindow)
        window._comparison_entries = [("Greedy", (), ()), ("Genetic", (), ())]
        window.map_zoom = 1.0
        window.map_offset_x = 0.0
        window.map_offset_y = 0.0
        window.draw_problem = lambda: None

        result = window.zoom_map(SimpleNamespace(delta=0, num=4, x=300, y=200))

        self.assertEqual(result, "break")
        self.assertEqual(window.map_zoom, 1.1)
        self.assertAlmostEqual(window.map_offset_x, -30.0)
        self.assertAlmostEqual(window.map_offset_y, -20.0)

    def test_overlapping_route_segments_get_separate_curves(self) -> None:
        first_lane = _route_segment_path(
            (0.0, 0.0), (100.0, 0.0), (0.0, 0.0), (100.0, 0.0), 0, 2
        )
        second_lane = _route_segment_path(
            (0.0, 0.0), (100.0, 0.0), (0.0, 0.0), (100.0, 0.0), 1, 2
        )

        self.assertLess(first_lane[len(first_lane) // 2][1], 0.0)
        self.assertGreater(second_lane[len(second_lane) // 2][1], 0.0)
        self.assertEqual(_point_along_path(first_lane, 0.0), (0.0, 0.0))
        self.assertEqual(_point_along_path(first_lane, 1.0), (100.0, 0.0))

    def test_sample_data_has_fixed_coordinates_and_distinct_station_rates(self) -> None:
        self.assertEqual((SAMPLE_PROBLEM.depot.x, SAMPLE_PROBLEM.depot.y), (0.0, 0.0))
        self.assertEqual(len({(node.x, node.y) for node in DELIVERIES}), len(DELIVERIES))
        self.assertEqual(
            len({station.charge_rate_kw for station in CHARGING_STATIONS}),
            len(CHARGING_STATIONS),
        )

    def test_sample_problem_supports_up_to_fifty_customers(self) -> None:
        problem = make_sample_problem(50, 2, 5)

        self.assertEqual(len(problem.deliveries), 50)
        self.assertEqual(len(problem.stations), 2)
        self.assertEqual(problem.fleet_size, 5)
        self.assertEqual(len({delivery.id for delivery in problem.deliveries}), 50)
        self.assertEqual(len(ALL_DELIVERIES), MAX_CUSTOMERS)
        fleet = make_sample_problem(50, 2, 50).vehicles
        self.assertTrue(
            all(25.0 <= vehicle.battery_capacity_kwh <= 35.0 for vehicle in fleet)
        )
        self.assertTrue(
            all(100.0 <= vehicle.payload_capacity_kg <= 150.0 for vehicle in fleet)
        )
        self.assertGreater(
            len({vehicle.battery_capacity_kwh for vehicle in fleet}),
            1,
        )
        self.assertGreater(
            len({vehicle.payload_capacity_kg for vehicle in fleet}),
            1,
        )
        speeds = [vehicle.average_speed_kmh for vehicle in fleet]
        self.assertTrue(
            all(45.0 <= speed <= 60.0 for speed in speeds)
        )
        self.assertTrue(
            all(0.20 <= vehicle.consumption_kwh_per_km <= 0.70 for vehicle in fleet)
        )
        self.assertTrue(
            all(0.10 <= vehicle.load_consumption_factor <= 0.60 for vehicle in fleet)
        )
        self.assertEqual(len({vehicle.color for vehicle in fleet}), 50)
        self.assertEqual(len({vehicle.color_name for vehicle in fleet}), 50)
        self.assertTrue(all(vehicle.color_name for vehicle in fleet))

    def test_fixed_vehicle_mode_is_repeatable_and_random_mode_changes(self) -> None:
        fixed_first = make_sample_problem(12, 2, 6, randomize_vehicles=False)
        fixed_second = make_sample_problem(12, 2, 6, randomize_vehicles=False)
        random_first = make_sample_problem(12, 2, 6, randomize_vehicles=True)
        random_second = make_sample_problem(12, 2, 6, randomize_vehicles=True)

        self.assertEqual(fixed_first.vehicles, fixed_second.vehicles)
        self.assertNotEqual(
            tuple(vehicle.battery_capacity_kwh for vehicle in random_first.vehicles),
            tuple(vehicle.battery_capacity_kwh for vehicle in random_second.vehicles),
        )

    def test_genetic_operator_options_have_expected_defaults_and_variants(self) -> None:
        defaults = GeneticConfig()
        self.assertEqual(defaults.parent_selection, "Tournament")
        self.assertEqual(defaults.crossover_method, "OX1")
        self.assertEqual(defaults.mutation_method, "Swap")
        self.assertEqual(defaults.survivor_selection, "Elitism")
        self.assertEqual(defaults.elite_count, 2)
        self.assertEqual(defaults.tournament_size, 3)
        self.assertEqual(defaults.local_search_checks, 12)
        self.assertEqual(defaults.local_search_method, "2-opt")

        configured = GeneticConfig(
            population_size=8,
            generations=2,
            parent_selection="Rank roulette",
            crossover_method="PMX",
            mutation_method="Inversion",
            survivor_selection="Generational",
            elite_count=0,
            tournament_size=4,
            local_search_checks=24,
            local_search_method="3-opt",
        )
        self.assertEqual(configured.parent_selection, "Rank roulette")
        self.assertEqual(configured.crossover_method, "PMX")
        self.assertEqual(configured.mutation_method, "Inversion")
        self.assertEqual(configured.survivor_selection, "Generational")
        self.assertEqual(configured.local_search_method, "3-opt")

    def test_alternative_genetic_operators_return_valid_solutions(self) -> None:
        for parent_selection in ("Tournament", "Rank roulette"):
            for crossover_method in ("OX1", "PMX"):
                for mutation_method in ("Swap", "Inversion"):
                    for survivor_selection in ("Elitism", "Generational"):
                        config = GeneticConfig(
                            population_size=8,
                            generations=2,
                            local_search_checks=4,
                            parent_selection=parent_selection,
                            crossover_method=crossover_method,
                            mutation_method=mutation_method,
                            survivor_selection=survivor_selection,
                            elite_count=2 if survivor_selection == "Elitism" else 0,
                        )
                        solution = genetic_search(SAMPLE_PROBLEM, config, seed=5)
                        metrics = evaluate_solution(SAMPLE_PROBLEM, solution)
                        self.assertEqual(
                            set(solution.delivery_order),
                            set(SAMPLE_PROBLEM.delivery_by_id),
                        )
                        self.assertEqual(
                            len(solution.charging_plan),
                            len(solution.delivery_order) + SAMPLE_PROBLEM.fleet_size,
                        )

    def test_charging_rate_changes_charge_time(self) -> None:
        def make_problem(rate: float) -> RoutingProblem:
            return RoutingProblem(
                depot=Depot("depot", 0.0, 0.0),
                deliveries=(DeliveryNode("D1", 2.0, 0.0, 1.0, 0.0, 100.0),),
                stations=(ChargingStation("C1", 1.0, 0.0, rate, setup_min=0.0),),
                vehicle=Vehicle(5.0, 10.0, 1.0, 30.0, 0.0),
            )

        slow = evaluate_solution(make_problem(10.0), Solution(("D1",), (("C1",), ())))
        fast = evaluate_solution(make_problem(20.0), Solution(("D1",), (("C1",), ())))
        self.assertGreater(slow.charging_time_min, fast.charging_time_min)
        self.assertEqual(slow.charging_stops, 1)

    def test_battery_capacity_changes_full_charge_time(self) -> None:
        def full_charge_time(capacity_kwh: float) -> float:
            problem = RoutingProblem(
                depot=Depot("depot", 0.0, 0.0),
                deliveries=(
                    DeliveryNode("D1", capacity_kwh, 0.0, 0.0, 0.0, 1000.0),
                ),
                stations=(
                    ChargingStation("C1", capacity_kwh, 0.0, 10.0, setup_min=0.0),
                ),
                vehicle=Vehicle(capacity_kwh, 100.0, 1.0, 30.0, 0.0),
            )
            metrics = evaluate_solution(
                problem,
                Solution(("D1",), (("C1",), ())),
            )
            self.assertTrue(metrics.feasible)
            return metrics.charging_time_min

        self.assertEqual(full_charge_time(10.0), 2 * full_charge_time(5.0))

    def test_greedy_prefers_the_faster_station_on_the_same_route(self) -> None:
        problem = RoutingProblem(
            depot=Depot("depot", 0.0, 0.0),
            deliveries=(DeliveryNode("D1", 4.0, 0.0, 1.0, 0.0, 100.0),),
            stations=(
                ChargingStation("slow", 3.0, 0.0, 1.0, setup_min=0.0),
                ChargingStation("fast", 3.0, 0.0, 100.0, setup_min=0.0),
            ),
            vehicle=Vehicle(2.4, 10.0, 0.6, 30.0, 0.0),
        )

        solution = greedy_solution(problem)

        self.assertIn("fast", solution.charging_plan[0])

    def test_vehicle_consumption_increases_with_delivery_load(self) -> None:
        def make_problem(load_factor: float) -> RoutingProblem:
            return RoutingProblem(
                depot=Depot("depot", 0.0, 0.0),
                deliveries=(DeliveryNode("D1", 1.0, 0.0, 50.0, 0.0, 100.0),),
                stations=(),
                vehicle=Vehicle(10.0, 100.0, 0.5, 30.0, 0.0, load_factor),
            )

        solution = Solution(("D1",), ((), ()))
        no_load_effect = evaluate_solution(make_problem(0.0), solution)
        load_effect = evaluate_solution(make_problem(0.5), solution)

        self.assertGreater(load_effect.energy_used_kwh, no_load_effect.energy_used_kwh)

    def test_timeline_records_charging_delivery_and_depot_return(self) -> None:
        problem = RoutingProblem(
            depot=Depot("depot", 0.0, 0.0),
            deliveries=(
                DeliveryNode("D1", 2.0, 0.0, 1.0, 0.0, 100.0, service_min=4.0),
                DeliveryNode("D2", 4.0, 0.0, 1.0, 0.0, 100.0, service_min=6.0),
            ),
            stations=(ChargingStation("C1", 3.0, 0.0, 20.0, setup_min=1.0),),
            vehicle=Vehicle(5.0, 10.0, 1.0, 30.0, 0.0),
        )

        metrics = evaluate_solution(
            problem,
            Solution(("D1", "D2"), (("C1",), (), ())),
        )
        timeline = metrics.route_timeline[0]

        self.assertEqual([visit.location_id for visit in timeline], ["depot", "C1", "D1", "D2", "depot"])
        delivery_one = next(visit for visit in timeline if visit.location_id == "D1")
        station = next(visit for visit in timeline if visit.location_id == "C1")
        self.assertGreater(delivery_one.departure_time_min, delivery_one.arrival_time_min)
        self.assertEqual(delivery_one.service_time_min, 4.0)
        self.assertGreater(station.charging_time_min, 0.0)
        self.assertGreater(metrics.route_completion_times_min[0], delivery_one.departure_time_min)
        payload_visits = [visit.remaining_payload_kg for visit in timeline]
        self.assertEqual(payload_visits[-1], 0.0)
        self.assertTrue(all(payload <= payload_visits[0] for payload in payload_visits))

    def test_each_route_uses_its_own_vehicle_capacity(self) -> None:
        problem = RoutingProblem(
            depot=Depot("depot", 0.0, 0.0),
            deliveries=(
                DeliveryNode("D1", 1.0, 0.0, 6.0, 0.0, 100.0),
                DeliveryNode("D2", 2.0, 0.0, 6.0, 0.0, 100.0),
            ),
            stations=(),
            vehicle=Vehicle(20.0, 10.0, 0.1, 30.0, 0.0),
            fleet_size=2,
            vehicles=(
                Vehicle(20.0, 10.0, 0.1, 30.0, 0.0),
                Vehicle(30.0, 20.0, 0.2, 40.0, 0.0),
            ),
        )
        solution = Solution(("D1", "D2"), ((), (), (), ()), (1,))

        metrics = evaluate_solution(problem, solution)

        self.assertTrue(metrics.feasible)
        self.assertEqual(len(metrics.routes), 2)
        self.assertGreater(
            metrics.route_completion_times_min[1],
            metrics.route_completion_times_min[0],
        )

    def test_evaluator_requires_each_delivery_once(self) -> None:
        invalid = Solution(("D1", "D1"), ((), (), ()))
        with self.assertRaises(ValueError):
            evaluate_solution(SAMPLE_PROBLEM, invalid)

    def test_evaluator_rejects_empty_vehicle_routes(self) -> None:
        invalid = Solution(
            tuple(SAMPLE_PROBLEM.delivery_by_id),
            tuple(() for _ in range(len(SAMPLE_PROBLEM.deliveries) + 2)),
            (0,),
        )
        with self.assertRaises(ValueError):
            evaluate_solution(SAMPLE_PROBLEM, invalid)

    def test_genetic_and_mutation_rates_accept_zero_and_one(self) -> None:
        for crossover in (0.0, 1.0):
            for mutation in (0.0, 1.0):
                config = GeneticConfig(
                    population_size=4,
                    generations=1,
                    crossover_rate=crossover,
                    mutation_rate=mutation,
                )
                self.assertEqual(config.crossover_rate, crossover)
                self.assertEqual(config.mutation_rate, mutation)

        with self.assertRaises(ValueError):
            GeneticConfig(crossover_rate=1.1)
        with self.assertRaises(ValueError):
            GeneticConfig(mutation_rate=-0.1)

    def test_genetic_search_handles_a_single_delivery(self) -> None:
        problem = RoutingProblem(
            depot=Depot("depot", 0.0, 0.0),
            deliveries=(DeliveryNode("D1", 1.0, 0.0, 1.0, 0.0, 100.0),),
            stations=(),
            vehicle=Vehicle(5.0, 10.0, 1.0, 30.0, 0.0),
        )
        solution = genetic_search(
            problem,
            GeneticConfig(population_size=4, generations=1),
            seed=1,
        )
        self.assertEqual(solution.delivery_order, ("D1",))
        self.assertTrue(evaluate_solution(problem, solution).feasible)

    def test_evolutionary_searches_report_best_objective_per_generation(self) -> None:
        config = GeneticConfig(population_size=8, generations=3, local_search_checks=4)
        for search in (genetic_search, memetic_search):
            history: dict[int, float] = {}
            solution = search(
                SAMPLE_PROBLEM,
                config,
                seed=3,
                progress_callback=lambda generation, objective: history.__setitem__(
                    generation, objective
                ),
            )

            self.assertEqual(sorted(history), [0, 1, 2, 3])
            self.assertTrue(
                all(
                    later <= earlier
                    for earlier, later in zip(
                        history.values(), list(history.values())[1:]
                    )
                )
            )
            self.assertAlmostEqual(
                history[3],
                evaluate_solution(SAMPLE_PROBLEM, solution).objective,
            )

    def test_three_opt_memetic_search_returns_a_valid_solution(self) -> None:
        config = GeneticConfig(
            population_size=8,
            generations=3,
            local_search_checks=4,
            local_search_method="3-opt",
        )
        solution = memetic_search(SAMPLE_PROBLEM, config, seed=3)
        metrics = evaluate_solution(SAMPLE_PROBLEM, solution)

        self.assertEqual(
            set(solution.delivery_order),
            set(SAMPLE_PROBLEM.delivery_by_id),
        )
        self.assertEqual(
            len(solution.charging_plan),
            len(solution.delivery_order) + SAMPLE_PROBLEM.fleet_size,
        )
        self.assertTrue(metrics.feasible)

    def test_searches_return_complete_solutions_and_are_repeatable(self) -> None:
        config = GeneticConfig(population_size=8, generations=3, local_search_checks=4)
        baseline = greedy_solution(SAMPLE_PROBLEM)
        baseline_metrics = evaluate_solution(SAMPLE_PROBLEM, baseline)
        self.assertTrue(baseline_metrics.feasible)
        first = genetic_search(SAMPLE_PROBLEM, config, seed=3)
        second = genetic_search(SAMPLE_PROBLEM, config, seed=3)
        self.assertEqual(first, second)
        for solution in (
            baseline,
            first,
            memetic_search(SAMPLE_PROBLEM, config, seed=3),
        ):
            metrics = evaluate_solution(SAMPLE_PROBLEM, solution)
            self.assertEqual(set(solution.delivery_order), set(SAMPLE_PROBLEM.delivery_by_id))
            self.assertEqual(
                len(solution.charging_plan),
                len(solution.delivery_order) + SAMPLE_PROBLEM.fleet_size,
            )
            self.assertEqual(len(metrics.routes), SAMPLE_PROBLEM.fleet_size)
            self.assertTrue(metrics.feasible)
            self.assertGreater(metrics.objective, 0.0)


if __name__ == "__main__":
    unittest.main()
