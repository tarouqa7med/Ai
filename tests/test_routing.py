import unittest
from types import SimpleNamespace

from ev_routing.gui import (
    RoutingWindow,
    _fixed_gui_problem,
    _point_along_path,
    _route_segment_path,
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
from ev_routing.solver import (
    GeneticConfig,
    evaluate_solution,
    genetic_search,
    greedy_solution,
    memetic_search,
)


class RoutingTests(unittest.TestCase):
    def test_map_zoom_and_drag_transform_map_coordinates(self) -> None:
        window = RoutingWindow.__new__(RoutingWindow)
        window.map_zoom = 1.0
        window.map_offset_x = 0.0
        window.map_offset_y = 0.0
        window._pan_last_x = None
        window._pan_last_y = None
        window.map_canvas = SimpleNamespace(
            configure=lambda **_kwargs: None,
            canvasx=lambda x: x,
            canvasy=lambda y: y,
        )
        window.draw_problem = lambda: None

        self.assertEqual(
            window.zoom_map(SimpleNamespace(delta=120, num=0, x=50, y=40)),
            "break",
        )
        self.assertAlmostEqual(window.map_zoom, 1.1)
        self.assertAlmostEqual(window.map_offset_x, -5.0)
        self.assertAlmostEqual(window.map_offset_y, -4.0)

        window.start_pan(SimpleNamespace(x=10, y=20))
        window.pan_map(SimpleNamespace(x=30, y=5))

        self.assertAlmostEqual(window.map_offset_x, 15.0)
        self.assertAlmostEqual(window.map_offset_y, -19.0)
        transformed = window._transform_map_point(10.0, 20.0)
        self.assertAlmostEqual(transformed[0], 26.0)
        self.assertAlmostEqual(transformed[1], 3.0)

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

    def test_gui_problem_and_greedy_solution_are_repeatable(self) -> None:
        first = _fixed_gui_problem(6, 2, 2)
        second = _fixed_gui_problem(6, 2, 2)

        self.assertEqual(first, second)
        self.assertEqual(greedy_solution(first), greedy_solution(second))

    def test_greedy_result_text_does_not_include_variable_runtime(self) -> None:
        problem = _fixed_gui_problem(6, 2, 2)
        metrics = evaluate_solution(problem, greedy_solution(problem))
        window = RoutingWindow.__new__(RoutingWindow)

        first = window.format_result("Greedy baseline", metrics, 0.001)
        second = window.format_result("Greedy baseline", metrics, 0.9)

        self.assertEqual(first, second)
        self.assertIn("Runtime: not included (wall-clock time varies)", first)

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

    def test_evolutionary_searches_report_objective_by_generation(self) -> None:
        config = GeneticConfig(
            population_size=4,
            generations=3,
            local_search_checks=2,
        )
        for search in (genetic_search, memetic_search):
            progress: list[tuple[int, float]] = []
            solution = search(
                SAMPLE_PROBLEM,
                config,
                seed=3,
                progress_callback=lambda generation, objective: progress.append(
                    (generation, objective)
                ),
            )
            metrics = evaluate_solution(SAMPLE_PROBLEM, solution)

            self.assertEqual(
                [generation for generation, _ in progress],
                [0, 1, 2, 3],
            )
            self.assertEqual(progress[-1][1], metrics.objective)


if __name__ == "__main__":
    unittest.main()
