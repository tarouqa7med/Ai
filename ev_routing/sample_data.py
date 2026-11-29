"""Fixed, reproducible city-grid data for the example project.

Coordinates are kilometres on a simple Cartesian grid. Every charging station
has its own charging rate, in kW.
"""

import random

from .models import (
    ChargingStation,
    DeliveryNode,
    Depot,
    RoutingProblem,
    Vehicle,
)

MAX_CUSTOMERS = 50

DEPOT = Depot(id="depot", x=0.0, y=0.0)

DELIVERIES = (
    DeliveryNode("D1", 3.0, 2.0, 80.0, 20.0, 100.0),
    DeliveryNode("D2", 6.0, 1.0, 65.0, 45.0, 130.0),
    DeliveryNode("D3", 8.0, 5.0, 90.0, 80.0, 180.0),
    DeliveryNode("D4", 5.0, 7.0, 55.0, 100.0, 210.0),
    DeliveryNode("D5", 1.0, 8.0, 70.0, 65.0, 170.0),
    DeliveryNode("D6", -2.0, 5.0, 60.0, 35.0, 150.0),
)

_delivery_rng = random.Random(2026)
ALL_DELIVERIES = DELIVERIES + tuple(
    DeliveryNode(
        id=f"D{index}",
        x=round(_delivery_rng.uniform(-6.0, 10.0), 2),
        y=round(_delivery_rng.uniform(-2.0, 11.0), 2),
        demand_kg=round(_delivery_rng.uniform(3.0, 16.0), 1),
        window_start_min=0.0,
        window_end_min=720.0,
    )
    for index in range(len(DELIVERIES) + 1, MAX_CUSTOMERS + 1)
)

CHARGING_STATIONS = (
    ChargingStation("C1", 2.0, 3.0, charge_rate_kw=22.0),
    ChargingStation("C2", 6.0, 4.0, charge_rate_kw=50.0),
    ChargingStation("C3", 3.0, 7.0, charge_rate_kw=11.0),
    ChargingStation("C4", -1.0, 2.0, charge_rate_kw=35.0),
)

VEHICLE = Vehicle(
    battery_capacity_kwh=14.0,
    payload_capacity_kg=500.0,
    consumption_kwh_per_km=0.65,
    average_speed_kmh=30.0,
    degradation_per_km=0.00015,
    load_consumption_factor=0.3,
)


def _speeds_for_fleet(fleet_size: int) -> tuple[float, ...]:
    rng = random.Random(2027)
    slower_speeds = [25.0 + index * 0.2 for index in range(25)]
    faster_speeds = [35.0 + index * 0.2 for index in range(25)]
    rng.shuffle(slower_speeds)
    rng.shuffle(faster_speeds)
    return tuple(
        slower_speeds[index // 2]
        if index % 2 == 0
        else faster_speeds[index // 2]
        for index in range(fleet_size)
    )


def _vehicles_for_fleet(fleet_size: int) -> tuple[Vehicle, ...]:
    speeds = _speeds_for_fleet(fleet_size)
    return tuple(
        Vehicle(
            battery_capacity_kwh=14.0 + index * 0.5,
            payload_capacity_kg=350.0 + index * 8.0,
            consumption_kwh_per_km=round(0.55 + index * 0.005, 3),
            average_speed_kmh=speeds[index],
            degradation_per_km=0.0001 + index * 0.000001,
            load_consumption_factor=round(0.25 + index * 0.005, 3),
        )
        for index in range(fleet_size)
    )


SAMPLE_PROBLEM = RoutingProblem(
    depot=DEPOT,
    deliveries=DELIVERIES,
    stations=CHARGING_STATIONS,
    vehicle=VEHICLE,
    fleet_size=2,
    vehicles=_vehicles_for_fleet(2),
)


def make_sample_problem(
    customer_count: int,
    station_count: int,
    fleet_size: int,
) -> RoutingProblem:
    """Create a reproducible problem using the requested sample entity counts."""
    if not 1 <= customer_count <= MAX_CUSTOMERS:
        raise ValueError(f"Customer count must be between 1 and {MAX_CUSTOMERS}.")
    if not 0 <= station_count <= len(CHARGING_STATIONS):
        raise ValueError(f"Station count must be between 0 and {len(CHARGING_STATIONS)}.")
    if not 1 <= fleet_size <= customer_count:
        raise ValueError("Fleet size must be between 1 and the customer count.")

    return RoutingProblem(
        depot=DEPOT,
        deliveries=ALL_DELIVERIES[:customer_count],
        stations=CHARGING_STATIONS[:station_count],
        vehicle=VEHICLE,
        fleet_size=fleet_size,
        vehicles=_vehicles_for_fleet(fleet_size),
    )
