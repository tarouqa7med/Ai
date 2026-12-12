"""Shared routing evaluation and backwards-compatible solver exports."""

import math

from .models import (
    ChargingStation,
    DeliveryNode,
    LocationVisit,
    RouteMetrics,
    RoutingProblem,
    Solution,
    Vehicle,
)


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


from .Algorithms.greedy import greedy_solution
from .Algorithms.genetic import GeneticConfig, genetic_search
from .Algorithms.mimetic import memetic_search
