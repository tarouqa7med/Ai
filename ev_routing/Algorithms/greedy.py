"""Nearest-neighbor greedy routing algorithm."""

from __future__ import annotations

from ..models import ChargingStation, DeliveryNode, RoutingProblem, Solution
from ..solver import (
    _consumption_rate,
    _coordinates,
    _distance,
    _effective_capacity,
    _travel,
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
