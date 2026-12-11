"""Greedy, genetic, and memetic solvers for the EV routing problem."""

from dataclasses import dataclass
import math
import random
from typing import Callable

from .models import (
    ChargingStation,
    DeliveryNode,
    LocationVisit,
    RouteMetrics,
    RoutingProblem,
    Solution,
    Vehicle,
)


@dataclass(frozen=True)
class GeneticConfig:
    population_size: int = 48
    generations: int = 100
    mutation_rate: float = 0.25
    crossover_rate: float = 0.8
    elite_count: int = 2
    tournament_size: int = 3
    local_search_checks: int = 12

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("Population size must be at least 4.")
        if self.generations < 1:
            raise ValueError("Generation count must be at least 1.")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("Mutation rate must be between 0 and 1.")
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("Crossover rate must be between 0 and 1.")
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError("Elite count must be positive and smaller than the population.")
        if self.tournament_size < 1 or self.local_search_checks < 0:
            raise ValueError("Tournament size must be positive and local-search checks non-negative.")


def _distance(
    first: tuple[float, float],
    second: tuple[float, float],
) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _coordinates(node: object) -> tuple[float, float]:
    return (getattr(node, "x"), getattr(node, "y"))


def _effective_capacity(vehicle: Vehicle, distance_so_far_km: float) -> float:
    remaining_fraction = max(0.5, 1.0 - vehicle.degradation_per_km * distance_so_far_km)
    return vehicle.battery_capacity_kwh * remaining_fraction


def _consumption_rate(vehicle: Vehicle, load_kg: float) -> float:
    load_fraction = max(0.0, load_kg) / vehicle.payload_capacity_kg
    return vehicle.consumption_kwh_per_km * (
        1.0 + vehicle.load_consumption_factor * load_fraction
    )


def _travel(
    vehicle: Vehicle,
    target: object,
    current: object,
    battery_kwh: float,
    distance_so_far_km: float,
    load_kg: float,
) -> tuple[float, float, float, float, int, float]:
    """Advance to one node and return updated battery, distance, energy, time, violations, deficit."""
    distance = _distance(_coordinates(current), _coordinates(target))
    energy = distance * _consumption_rate(vehicle, load_kg)
    deficit = max(0.0, energy - battery_kwh)
    violations = int(deficit > 1e-9)
    battery_after = max(0.0, battery_kwh - energy)
    new_distance = distance_so_far_km + distance
    battery_after = min(battery_after, _effective_capacity(vehicle, new_distance))
    driving_time = distance / vehicle.average_speed_kmh * 60.0
    return battery_after, new_distance, energy, driving_time, violations, deficit


def evaluate_solution(problem: RoutingProblem, solution: Solution) -> RouteMetrics:
    """Evaluate one complete delivery order and its explicit charging-stop plan."""
    expected_ids = set(problem.delivery_by_id)
    if len(solution.delivery_order) != len(expected_ids) or set(solution.delivery_order) != expected_ids:
        raise ValueError("A solution must visit every delivery exactly once.")
    if len(solution.route_breaks) != problem.fleet_size - 1:
        raise ValueError("A solution needs one route boundary between each pair of vehicles.")
    if (
        any(
            not 0 < boundary < len(solution.delivery_order)
            for boundary in solution.route_breaks
        )
        or any(
            first >= second
            for first, second in zip(solution.route_breaks, solution.route_breaks[1:])
        )
    ):
        raise ValueError("Route boundaries must be strictly increasing interior positions.")
    if len(solution.charging_plan) != len(solution.delivery_order) + problem.fleet_size:
        raise ValueError("Charging plan needs one slot per delivery and one return slot per vehicle.")
    unknown_stations = {
        station_id
        for stops in solution.charging_plan
        for station_id in stops
        if station_id not in problem.station_by_id
    }
    if unknown_stations:
        raise ValueError(f"Unknown charging station IDs: {sorted(unknown_stations)}")

    distance_total = 0.0
    driving_time = 0.0
    energy_used = 0.0
    charging_time = 0.0
    waiting_time = 0.0
    service_time = 0.0
    lateness = 0.0
    violations = 0
    charging_stops = 0
    overload_total = 0.0
    routes: list[tuple[str, ...]] = []
    route_completion_times: list[float] = []
    route_timeline: list[tuple[LocationVisit, ...]] = []
    boundaries = (0,) + solution.route_breaks + (len(solution.delivery_order),)
    plan_index = 0

    for route_index, (route_start, route_end) in enumerate(
        zip(boundaries, boundaries[1:])
    ):
        vehicle = problem.vehicles[route_index]
        current: object = problem.depot
        battery = vehicle.battery_capacity_kwh
        distance_so_far = 0.0
        elapsed = 0.0
        route = [problem.depot.id]
        route_deliveries = [
            problem.delivery_by_id[delivery_id]
            for delivery_id in solution.delivery_order[route_start:route_end]
        ]
        timeline = [
            LocationVisit(
                location_id=problem.depot.id,
                previous_location_id=problem.depot.id,
                distance_km=0.0,
                driving_time_min=0.0,
                charging_time_min=0.0,
                waiting_time_min=0.0,
                service_time_min=0.0,
                arrival_time_min=0.0,
                departure_time_min=0.0,
                battery_kwh=battery,
            )
        ]
        route_load = sum(delivery.demand_kg for delivery in route_deliveries)
        remaining_load = route_load
        timeline[0] = LocationVisit(
            location_id=problem.depot.id,
            previous_location_id=problem.depot.id,
            distance_km=0.0,
            driving_time_min=0.0,
            charging_time_min=0.0,
            waiting_time_min=0.0,
            service_time_min=0.0,
            arrival_time_min=0.0,
            departure_time_min=0.0,
            battery_kwh=battery,
            remaining_payload_kg=remaining_load,
        )
        overload = max(0.0, route_load - vehicle.payload_capacity_kg)
        overload_total += overload
        if overload > 1e-9:
            violations += 1

        for target in route_deliveries + [None]:
            for station_id in solution.charging_plan[plan_index]:
                station = problem.station_by_id[station_id]
                battery, distance_so_far, energy, drive_minutes, broken, _ = _travel(
                    vehicle,
                    station,
                    current,
                    battery,
                    distance_so_far,
                    remaining_load,
                )
                distance_total += _distance(_coordinates(current), _coordinates(station))
                energy_used += energy
                driving_time += drive_minutes
                elapsed += drive_minutes
                violations += broken
                capacity = _effective_capacity(vehicle, distance_so_far)
                battery = min(battery, capacity)
                charge_amount = max(0.0, capacity - battery)
                charge_minutes = charge_amount / station.charge_rate_kw * 60.0 + station.setup_min
                battery += charge_amount
                elapsed += charge_minutes
                charging_time += charge_minutes
                charging_stops += 1
                route.append(station.id)
                timeline.append(
                    LocationVisit(
                        location_id=station.id,
                        previous_location_id=current.id,
                        distance_km=_distance(_coordinates(current), _coordinates(station)),
                        driving_time_min=drive_minutes,
                        charging_time_min=charge_minutes,
                        waiting_time_min=0.0,
                        service_time_min=0.0,
                        arrival_time_min=elapsed - charge_minutes,
                        departure_time_min=elapsed,
                        battery_kwh=battery,
                        remaining_payload_kg=remaining_load,
                    )
                )
                current = station

            next_node: object = target if target is not None else problem.depot
            previous_id = current.id
            segment_distance = _distance(_coordinates(current), _coordinates(next_node))
            battery, distance_so_far, energy, drive_minutes, broken, _ = _travel(
                vehicle,
                next_node,
                current,
                battery,
                distance_so_far,
                remaining_load,
            )
            distance_total += _distance(_coordinates(current), _coordinates(next_node))
            energy_used += energy
            driving_time += drive_minutes
            elapsed += drive_minutes
            violations += broken
            current = next_node
            route.append(next_node.id)
            plan_index += 1

            wait = 0.0
            service = 0.0
            arrival_time = elapsed
            if target is not None:
                wait = max(0.0, target.window_start_min - elapsed)
                late = max(0.0, elapsed - target.window_end_min)
                elapsed += wait + target.service_min
                waiting_time += wait
                lateness += late
                service_time += target.service_min
                service = target.service_min
                remaining_load -= target.demand_kg
            timeline.append(
                LocationVisit(
                    location_id=next_node.id,
                    previous_location_id=previous_id,
                    distance_km=segment_distance,
                    driving_time_min=drive_minutes,
                    charging_time_min=0.0,
                    waiting_time_min=wait,
                    service_time_min=service,
                    arrival_time_min=arrival_time,
                    departure_time_min=elapsed,
                    battery_kwh=battery,
                    remaining_payload_kg=remaining_load,
                )
            )
        routes.append(tuple(route))
        route_completion_times.append(elapsed)
        route_timeline.append(tuple(timeline))

    # Driving time, charging delay, energy use, waiting, and constraint penalties.
    objective = (
        driving_time
        + charging_time
        + waiting_time
        + 2.5 * energy_used
        + 15.0 * charging_stops
        + 30.0 * lateness
        + 5000.0 * violations
        + 500.0 * overload_total
    )
    return RouteMetrics(
        objective=objective,
        feasible=violations == 0 and lateness <= 1e-9,
        distance_km=distance_total,
        driving_time_min=driving_time,
        energy_used_kwh=energy_used,
        charging_time_min=charging_time,
        charging_stops=charging_stops,
        waiting_time_min=waiting_time,
        service_time_min=service_time,
        lateness_min=lateness,
        violations=violations,
        routes=tuple(routes),
        route_completion_times_min=tuple(route_completion_times),
        route_timeline=tuple(route_timeline),
    )


def _nearest_neighbor_order(problem: RoutingProblem) -> tuple[str, ...]:
    remaining = set(problem.delivery_by_id)
    order: list[str] = []
    current: object = problem.depot
    elapsed = 0.0
    average_speed = sum(vehicle.average_speed_kmh for vehicle in problem.vehicles) / len(
        problem.vehicles
    )
    while remaining:
        def score(delivery_id: str) -> tuple[float, float, str]:
            delivery = problem.delivery_by_id[delivery_id]
            travel = _distance(_coordinates(current), _coordinates(delivery))
            arrival = elapsed + travel / average_speed * 60.0
            late = max(0.0, arrival - delivery.window_end_min)
            return travel + 4.0 * late, travel, delivery_id

        selected = min(remaining, key=score)
        delivery = problem.delivery_by_id[selected]
        travel = _distance(_coordinates(current), _coordinates(delivery))
        elapsed += travel / average_speed * 60.0
        elapsed = max(elapsed, delivery.window_start_min) + delivery.service_min
        current = delivery
        order.append(selected)
        remaining.remove(selected)
    return tuple(order)


def greedy_solution(problem: RoutingProblem) -> Solution:
    """Build a nearest-neighbor delivery order with a deterministic charging plan."""
    order = _nearest_neighbor_order(problem)
    route_breaks: list[int] = []
    route_start = 0
    for route_index, vehicle in enumerate(problem.vehicles[:-1]):
        route_end = route_start
        route_load = 0.0
        remaining_deliveries = len(order) - route_start
        remaining_vehicles = len(problem.vehicles) - route_index - 1

        while (
            route_end < len(order)
            and remaining_deliveries - (route_end - route_start) > remaining_vehicles
        ):
            delivery = problem.delivery_by_id[order[route_end]]
            if route_load + delivery.demand_kg > vehicle.payload_capacity_kg:
                if route_end == route_start:
                    route_end += 1
                break
            route_load += delivery.demand_kg
            route_end += 1

        if route_end == route_start:
            route_end = min(route_start + 1, len(order))

        route_breaks.append(route_end)
        route_start = route_end

    route_breaks_tuple = tuple(route_breaks)
    boundaries = (0,) + route_breaks_tuple + (len(order),)
    plan: list[tuple[str, ...]] = []

    for route_index, (route_start, route_end) in enumerate(
        zip(boundaries, boundaries[1:])
    ):
        vehicle = problem.vehicles[route_index]
        current: object = problem.depot
        battery = vehicle.battery_capacity_kwh
        distance_so_far = 0.0
        targets: list[object] = [
            problem.delivery_by_id[item] for item in order[route_start:route_end]
        ]
        targets.append(problem.depot)
        remaining_load = sum(
            target.demand_kg
            for target in targets
            if isinstance(target, DeliveryNode)
        )

        for target in targets:
            slot_stops: list[str] = []
            while True:
                needed = (
                    _distance(_coordinates(current), _coordinates(target))
                    * _consumption_rate(vehicle, remaining_load)
                )
                if needed <= battery + 1e-9:
                    break

                candidates: list[tuple[float, str, ChargingStation]] = []
                for station in problem.stations:
                    if station.id == getattr(current, "id"):
                        continue
                    to_station_distance = _distance(
                        _coordinates(current), _coordinates(station)
                    )
                    to_station = (
                        to_station_distance * _consumption_rate(vehicle, remaining_load)
                    )
                    if to_station > battery + 1e-9:
                        continue
                    projected_distance = distance_so_far + to_station_distance
                    after_arrival_capacity = _effective_capacity(
                        vehicle, projected_distance
                    )
                    battery_at_station = min(
                        max(0.0, battery - to_station),
                        after_arrival_capacity,
                    )
                    charge_time = (
                        max(0.0, after_arrival_capacity - battery_at_station)
                        / station.charge_rate_kw
                        * 60.0
                        + station.setup_min
                    )
                    onward_distance = _distance(
                        _coordinates(station), _coordinates(target)
                    )
                    onward = (
                        onward_distance * _consumption_rate(vehicle, remaining_load)
                    )
                    if onward <= after_arrival_capacity + 1e-9:
                        score = (
                            (to_station_distance + onward_distance)
                            / vehicle.average_speed_kmh
                            * 60.0
                            + charge_time
                            + 2.5 * (to_station + onward)
                            + 15.0
                        )
                        candidates.append((score, station.id, station))

                if not candidates:
                    break
                _, _, station = min(candidates)
                battery, distance_so_far, _, _, _, _ = _travel(
                    vehicle,
                    station,
                    current,
                    battery,
                    distance_so_far,
                    remaining_load,
                )
                battery = _effective_capacity(vehicle, distance_so_far)
                slot_stops.append(station.id)
                current = station

            plan.append(tuple(slot_stops))
            battery, distance_so_far, _, _, _, _ = _travel(
                vehicle,
                target,
                current,
                battery,
                distance_so_far,
                remaining_load,
            )
            current = target
            if isinstance(target, DeliveryNode):
                remaining_load -= target.demand_kg

    return Solution(order, tuple(plan), route_breaks_tuple)


def _random_solution(problem: RoutingProblem, rng: random.Random) -> Solution:
    order = list(problem.delivery_by_id)
    rng.shuffle(order)
    plan: list[tuple[str, ...]] = []
    station_ids = tuple(problem.station_by_id)
    for _ in range(len(order) + problem.fleet_size):
        if station_ids and rng.random() < 0.35:
            plan.append((rng.choice(station_ids),))
        else:
            plan.append(())
    route_breaks = tuple(
        (index * len(order)) // problem.fleet_size
        for index in range(1, problem.fleet_size)
    )
    return Solution(tuple(order), tuple(plan), route_breaks)


def _order_crossover(
    first: tuple[str, ...],
    second: tuple[str, ...],
    rng: random.Random,
) -> tuple[str, ...]:
    if len(first) < 2:
        return first
    start, end = sorted(rng.sample(range(len(first)), 2))
    child: list[str | None] = [None] * len(first)
    child[start : end + 1] = first[start : end + 1]
    remaining = [gene for gene in second if gene not in child]
    fill_positions = [index for index, gene in enumerate(child) if gene is None]
    for index, gene in zip(fill_positions, remaining):
        child[index] = gene
    return tuple(gene for gene in child if gene is not None)


def _crossover(first: Solution, second: Solution, rng: random.Random) -> Solution:
    order = _order_crossover(first.delivery_order, second.delivery_order, rng)
    start, end = sorted(rng.sample(range(len(first.charging_plan)), 2))
    plan = tuple(
        first.charging_plan[index] if start <= index <= end else second.charging_plan[index]
        for index in range(len(first.charging_plan))
    )
    route_breaks = first.route_breaks if rng.random() < 0.5 else second.route_breaks
    return Solution(order, plan, route_breaks)


def _mutate(solution: Solution, problem: RoutingProblem, rng: random.Random) -> Solution:
    order = list(solution.delivery_order)
    plan = [list(stops) for stops in solution.charging_plan]
    if len(order) > 1 and rng.random() < 0.5:
        first, second = rng.sample(range(len(order)), 2)
        order[first], order[second] = order[second], order[first]

    if problem.stations:
        slot = rng.randrange(len(plan))
        if plan[slot] and rng.random() < 0.5:
            plan[slot].pop(rng.randrange(len(plan[slot])))
        elif len(plan[slot]) < 2:
            station_id = rng.choice(tuple(problem.station_by_id))
            if not plan[slot] or plan[slot][-1] != station_id:
                plan[slot].append(station_id)
    route_breaks = list(solution.route_breaks)
    if route_breaks and rng.random() < 0.25:
        boundary_index = rng.randrange(len(route_breaks))
        available_boundaries = set(range(1, len(order))) - set(
            route_breaks[:boundary_index] + route_breaks[boundary_index + 1 :]
        )
        if available_boundaries:
            route_breaks[boundary_index] = rng.choice(sorted(available_boundaries))
            route_breaks.sort()
    return Solution(tuple(order), tuple(tuple(stops) for stops in plan), tuple(route_breaks))


def _tournament(
    population: list[Solution],
    scores: list[float],
    rng: random.Random,
    size: int,
) -> Solution:
    contestants = rng.sample(range(len(population)), min(size, len(population)))
    winner = min(contestants, key=lambda index: scores[index])
    return population[winner]


def _two_opt_improvement(
    problem: RoutingProblem,
    solution: Solution,
    checks: int,
) -> Solution:
    best = solution
    best_metrics = evaluate_solution(problem, best)
    if not best_metrics.feasible:
        return best

    tested = 0
    order_length = len(solution.delivery_order)
    for first in range(order_length - 1):
        for last in range(first + 1, order_length):
            candidate_order = (
                solution.delivery_order[:first]
                + tuple(reversed(solution.delivery_order[first : last + 1]))
                + solution.delivery_order[last + 1 :]
            )
            candidate = Solution(candidate_order, best.charging_plan, best.route_breaks)
            metrics = evaluate_solution(problem, candidate)
            tested += 1
            if metrics.feasible and metrics.objective < best_metrics.objective:
                best, best_metrics = candidate, metrics
            if tested >= checks:
                return best
    return best


def _search(
    problem: RoutingProblem,
    config: GeneticConfig,
    seed: int,
    use_local_search: bool,
    progress_callback: Callable[[int, float], None] | None = None,
) -> Solution:
    rng = random.Random(seed)
    population = [greedy_solution(problem)]
    population.extend(
        _random_solution(problem, rng) for _ in range(config.population_size - 1)
    )
    scores = [evaluate_solution(problem, solution).objective for solution in population]
    if progress_callback is not None:
        progress_callback(0, min(scores))

    for generation in range(config.generations):
        ranked = sorted(range(len(population)), key=lambda index: scores[index])
        next_population = [population[index] for index in ranked[: config.elite_count]]
        while len(next_population) < config.population_size:
            parent_a = _tournament(population, scores, rng, config.tournament_size)
            parent_b = _tournament(population, scores, rng, config.tournament_size)
            if rng.random() < config.crossover_rate:
                child = _crossover(parent_a, parent_b, rng)
            else:
                child = parent_a
            if rng.random() < config.mutation_rate:
                child = _mutate(child, problem, rng)
            if use_local_search and rng.random() < 0.2:
                child = _two_opt_improvement(
                    problem, child, config.local_search_checks
                )
            next_population.append(child)
        population = next_population
        scores = [
            evaluate_solution(problem, solution).objective
            for solution in population
        ]
        if (
            progress_callback is not None
            and generation + 1 < config.generations
        ):
            progress_callback(generation + 1, min(scores))

    best = population[min(range(len(population)), key=lambda index: scores[index])]
    if use_local_search:
        best = _two_opt_improvement(problem, best, config.local_search_checks * 4)
    if progress_callback is not None:
        progress_callback(config.generations, evaluate_solution(problem, best).objective)
    return best


def genetic_search(
    problem: RoutingProblem,
    config: GeneticConfig = GeneticConfig(),
    seed: int = 7,
    *,
    progress_callback: Callable[[int, float], None] | None = None,
) -> Solution:
    """Search delivery order and charging stops with a genetic algorithm."""
    return _search(
        problem,
        config,
        seed,
        use_local_search=False,
        progress_callback=progress_callback,
    )


def memetic_search(
    problem: RoutingProblem,
    config: GeneticConfig = GeneticConfig(),
    seed: int = 7,
    *,
    progress_callback: Callable[[int, float], None] | None = None,
) -> Solution:
    """Run the genetic algorithm with battery-feasible 2-opt local refinement."""
    return _search(
        problem,
        config,
        seed,
        use_local_search=True,
        progress_callback=progress_callback,
    )
