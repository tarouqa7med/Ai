"""Fixed, reproducible city-grid data for the example project.

Coordinates are kilometres on a simple Cartesian grid. Every charging station
has its own charging rate, in kW.
"""

import random

from ..models import (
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
    battery_capacity_kwh=30.0,
    payload_capacity_kg=150.0,
    consumption_kwh_per_km=0.35,
    average_speed_kmh=52.0,
    degradation_per_km=0.00015,
    load_consumption_factor=0.30,
)

def _vehicle_color(index: int) -> tuple[str, str]:
    colors = (
        ("Blue", "#2f80ed"), ("Orange", "#e67e22"), ("Green", "#27ae60"),
        ("Purple", "#9b51e0"), ("Pink", "#e84393"), ("Cyan", "#00a8cc"),
        ("Amber", "#f39c12"), ("Teal", "#16a085"), ("Red", "#c0392b"),
        ("Violet", "#8e44ad"), ("Azure", "#2980b9"), ("Copper", "#d35400"),
        ("Mint", "#1abc9c"), ("Gray", "#7f8c8d"), ("Indigo", "#6c5ce7"),
        ("Sea Green", "#00b894"), ("Coral", "#e17055"), ("Sky Blue", "#0984e3"),
        ("Yellow", "#fdcb6e"), ("Lime", "#6ab04c"), ("Crimson", "#eb4d4b"),
        ("Turquoise", "#22a6b3"), ("Magenta", "#be2edd"), ("Goldenrod", "#f0932b"),
        ("Midnight", "#130f40"), ("Royal Blue", "#4834d4"), ("Olive", "#badc58"),
        ("Rose", "#ff7979"), ("Periwinkle", "#686de0"), ("Cream", "#f6e58d"),
        ("Peach", "#ffbe76"), ("Steel", "#95afc0"), ("Pale Cyan", "#dff9fb"),
        ("Gold", "#f9ca24"), ("Lavender", "#a29bfe"), ("Light Blue", "#74b9ff"),
        ("Aquamarine", "#55efc4"), ("Apricot", "#fab1a0"), ("Watermelon", "#ff7675"),
        ("Orchid", "#fd79a8"), ("Silver", "#b2bec3"), ("Charcoal", "#2d3436"),
        ("Lilac", "#cd84f1"), ("Blush", "#ffcccc"), ("Butter", "#fffa65"),
        ("Emerald", "#32ff7e"), ("Ice", "#7efff5"), ("Electric Blue", "#18dcff"),
        ("Bright Red", "#ff4d4d"), ("Spring Green", "#3ae374"),
    )
    return colors[index % len(colors)]


def _vehicles_for_fleet(fleet_size: int) -> tuple[Vehicle, ...]:
    rng = random.SystemRandom()
    vehicles = []
    for index in range(fleet_size):
        color_name, color_hex = _vehicle_color(index)
        vehicles.append(
            Vehicle(
                battery_capacity_kwh=round(rng.uniform(25.0, 35.0), 1),
                payload_capacity_kg=round(rng.uniform(100.0, 150.0), 1),
                consumption_kwh_per_km=round(rng.uniform(0.20, 0.70), 2),
                average_speed_kmh=round(rng.uniform(45.0, 60.0), 1),
                degradation_per_km=round(rng.uniform(0.00005, 0.00030), 6),
                load_consumption_factor=round(rng.uniform(0.10, 0.60), 2),
                color=color_hex,
                color_name=color_name,
            )
        )
    return tuple(vehicles)


def _fixed_vehicles_for_fleet(fleet_size: int) -> tuple[Vehicle, ...]:
    """Create the same vehicle specifications every time."""
    fixed_specs = (
        (30.0, 150.0, 0.35, 52.0, 0.000150, 0.30),
        (28.0, 100.0, 0.40, 50.0, 0.000180, 0.25),
        (27.0, 140.0, 0.45, 48.0, 0.000200, 0.35),
        (29.0, 120.0, 0.38, 55.0, 0.000160, 0.20),
        (35.0, 130.0, 0.42, 54.0, 0.000120, 0.40),
        (32.0, 110.0, 0.36, 56.0, 0.000140, 0.30),
        (26.0, 125.0, 0.50, 47.0, 0.000220, 0.45),
        (34.0, 145.0, 0.32, 58.0, 0.000100, 0.25),
        (31.0, 115.0, 0.44, 51.0, 0.000190, 0.35),
        (33.0, 135.0, 0.39, 57.0, 0.000130, 0.30),
    )

    vehicles = []
    for index in range(fleet_size):
        color_name, color_hex = _vehicle_color(index)
        battery, payload, consumption, speed, degradation, load_factor = fixed_specs[
            index % len(fixed_specs)
        ]
        vehicles.append(
            Vehicle(
                battery_capacity_kwh=battery,
                payload_capacity_kg=payload,
                consumption_kwh_per_km=consumption,
                average_speed_kmh=speed,
                degradation_per_km=degradation,
                load_consumption_factor=load_factor,
                color=color_hex,
                color_name=color_name,
            )
        )
    return tuple(vehicles)


SAMPLE_PROBLEM = RoutingProblem(
    depot=DEPOT,
    deliveries=DELIVERIES,
    stations=CHARGING_STATIONS,
    vehicle=VEHICLE,
    fleet_size=6,
    vehicles=_vehicles_for_fleet(6),
)


def make_sample_problem(
    customer_count: int,
    station_count: int,
    fleet_size: int,
    randomize_vehicles: bool = True,
) -> RoutingProblem:
    """Create a reproducible problem using the requested sample entity counts."""
    if not 1 <= customer_count <= MAX_CUSTOMERS:
        raise ValueError(f"Customer count must be between 1 and {MAX_CUSTOMERS}.")
    if not 0 <= station_count <= len(CHARGING_STATIONS):
        raise ValueError(f"Station count must be between 0 and {len(CHARGING_STATIONS)}.")
    if not 1 <= fleet_size <= customer_count:
        raise ValueError("Fleet size must be between 1 and the customer count.")

    vehicles = (
        _vehicles_for_fleet(fleet_size)
        if randomize_vehicles
        else _fixed_vehicles_for_fleet(fleet_size)
    )
    return RoutingProblem(
        depot=DEPOT,
        deliveries=ALL_DELIVERIES[:customer_count],
        stations=CHARGING_STATIONS[:station_count],
        vehicle=VEHICLE,
        fleet_size=fleet_size,
        vehicles=vehicles,
    )
