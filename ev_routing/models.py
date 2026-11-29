"""Data models for the electric-vehicle routing problem."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Depot:
    id: str
    x: float
    y: float


@dataclass(frozen=True)
class DeliveryNode:
    id: str
    x: float
    y: float
    demand_kg: float
    window_start_min: float
    window_end_min: float
    service_min: float = 5.0


@dataclass(frozen=True)
class ChargingStation:
    id: str
    x: float
    y: float
    charge_rate_kw: float
    setup_min: float = 2.0


@dataclass(frozen=True)
class Vehicle:
    battery_capacity_kwh: float
    payload_capacity_kg: float
    consumption_kwh_per_km: float
    average_speed_kmh: float
    degradation_per_km: float
    load_consumption_factor: float = 0.3
    color: str = "#2f80ed"
    color_name: str = "Blue"


@dataclass(frozen=True)
class RoutingProblem:
    depot: Depot
    deliveries: tuple[DeliveryNode, ...]
    stations: tuple[ChargingStation, ...]
    vehicle: Vehicle
    fleet_size: int = 1
    vehicles: tuple[Vehicle, ...] = ()

    def __post_init__(self) -> None:
        if not self.deliveries:
            raise ValueError("At least one delivery node is required.")
        if self.fleet_size < 1:
            raise ValueError("Fleet size must be at least one.")
        if self.fleet_size > len(self.deliveries):
            raise ValueError("Fleet size cannot exceed the number of deliveries.")
        vehicles = tuple(self.vehicles) or (self.vehicle,) * self.fleet_size
        if len(vehicles) != self.fleet_size:
            raise ValueError("Vehicle specifications must match the fleet size.")
        object.__setattr__(self, "vehicles", vehicles)

        node_ids = [self.depot.id]
        node_ids.extend(node.id for node in self.deliveries)
        node_ids.extend(station.id for station in self.stations)
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("Depot, delivery, and station IDs must be unique.")

        if any(delivery.demand_kg < 0 for delivery in self.deliveries):
            raise ValueError("Delivery demand cannot be negative.")
        if any(
            delivery.window_start_min > delivery.window_end_min
            or delivery.service_min < 0
            for delivery in self.deliveries
        ):
            raise ValueError("Delivery time windows and service times must be valid.")
        if any(
            station.charge_rate_kw <= 0 or station.setup_min < 0
            for station in self.stations
        ):
            raise ValueError("Charging rates must be positive and setup times non-negative.")

        for vehicle in (self.vehicle, *vehicles):
            if (
                vehicle.battery_capacity_kwh <= 0
                or vehicle.payload_capacity_kg <= 0
                or vehicle.consumption_kwh_per_km <= 0
                or vehicle.average_speed_kmh <= 0
                or not 0 <= vehicle.degradation_per_km < 1
                or vehicle.load_consumption_factor < 0
            ):
                raise ValueError(
                    "Vehicle capacities, consumption, speed, and degradation must be valid."
                )

    @property
    def delivery_by_id(self) -> dict[str, DeliveryNode]:
        return {delivery.id: delivery for delivery in self.deliveries}

    @property
    def station_by_id(self) -> dict[str, ChargingStation]:
        return {station.id: station for station in self.stations}


@dataclass(frozen=True)
class Solution:
    """A chromosome: delivery order, fleet split, and station stops for each route."""

    delivery_order: tuple[str, ...]
    charging_plan: tuple[tuple[str, ...], ...]
    route_breaks: tuple[int, ...] = ()


@dataclass(frozen=True)
class LocationVisit:
    """Timing and battery state at one location in a vehicle route."""

    location_id: str
    previous_location_id: str
    distance_km: float
    driving_time_min: float
    charging_time_min: float
    waiting_time_min: float
    service_time_min: float
    arrival_time_min: float
    departure_time_min: float
    battery_kwh: float
    remaining_payload_kg: float = 0.0


@dataclass(frozen=True)
class RouteMetrics:
    objective: float
    feasible: bool
    distance_km: float
    driving_time_min: float
    energy_used_kwh: float
    charging_time_min: float
    charging_stops: int
    waiting_time_min: float
    service_time_min: float
    lateness_min: float
    violations: int
    routes: tuple[tuple[str, ...], ...]
    route_completion_times_min: tuple[float, ...]
    route_timeline: tuple[tuple[LocationVisit, ...], ...] = ()

    @property
    def route(self) -> tuple[str, ...]:
        """Flatten routes for callers that do not need vehicle boundaries."""
        return tuple(node_id for route in self.routes for node_id in route)
