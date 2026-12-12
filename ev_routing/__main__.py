"""Run the sample greedy, genetic, and memetic route comparison."""

import argparse
from time import perf_counter
from typing import Callable

from .Algorithms import (
    GeneticConfig,
    genetic_search,
    greedy_solution,
    memetic_search,
)
from .models import RouteMetrics, RoutingProblem, Solution
from .gui.sample_data import SAMPLE_PROBLEM
from .solver import fitness_function


def _format_result(
    name: str,
    metrics: RouteMetrics,
    runtime_seconds: float,
    problem: RoutingProblem,
) -> str:
    routes = " | ".join(
        (
            f"Vehicle {index} "
            f"[{problem.vehicles[index - 1].color_name}, "
            f"{problem.vehicles[index - 1].battery_capacity_kwh:.1f} kWh, "
            f"{problem.vehicles[index - 1].payload_capacity_kg:.0f} kg, "
            f"{problem.vehicles[index - 1].average_speed_kmh:.1f} km/h, "
            f"finish {metrics.route_completion_times_min[index - 1]:.1f} min]: "
            + " -> ".join(route)
        )
        for index, route in enumerate(metrics.routes, start=1)
    )
    timelines = "\n".join(
        f"  Vehicle {index} timeline:\n"
        + "\n".join(
            (
                f"    - {visit.location_id}: arrive {visit.arrival_time_min:.1f} min"
                f", depart {visit.departure_time_min:.1f} min"
                f", drive {visit.driving_time_min:.1f} min"
                f", charge {visit.charging_time_min:.1f} min"
                f", wait {visit.waiting_time_min:.1f} min"
                f", service {visit.service_time_min:.1f} min"
                f", battery {visit.battery_kwh:.2f} kWh"
                f", payload left {visit.remaining_payload_kg:.1f} kg"
            )
            for visit in timeline
        )
        for index, timeline in enumerate(metrics.route_timeline, start=1)
    )
    return (
        f"{name}\n"
        f"  Routes: {routes}\n"
        f"{timelines}\n"
        f"  Feasible: {metrics.feasible} (violations={metrics.violations}, "
        f"lateness={metrics.lateness_min:.1f} min)\n"
        f"  Distance: {metrics.distance_km:.2f} km | "
        f"Drive: {metrics.driving_time_min:.1f} min | "
        f"Charge: {metrics.charging_time_min:.1f} min "
        f"({metrics.charging_stops} stops)\n"
        f"  Energy: {metrics.energy_used_kwh:.2f} kWh | "
        f"Objective: {metrics.objective:.2f} | Runtime: {runtime_seconds:.4f} s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare EV fleet routing algorithms.")
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the desktop GUI instead of printing results.",
    )
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--crossover", type=float, default=0.25)
    parser.add_argument("--mutation", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if args.gui:
        from .gui import main as gui_main

        gui_main()
        return

    config = GeneticConfig(
        population_size=args.population,
        generations=args.generations,
        crossover_rate=args.crossover,
        mutation_rate=args.mutation,
    )
    solvers: tuple[tuple[str, Callable[[], Solution]], ...] = (
        ("Greedy baseline", lambda: greedy_solution(SAMPLE_PROBLEM)),
        ("Genetic algorithm", lambda: genetic_search(SAMPLE_PROBLEM, config, args.seed)),
        ("Memetic algorithm", lambda: memetic_search(SAMPLE_PROBLEM, config, args.seed)),
    )
    results: dict[str, RouteMetrics] = {}
    for name, solve in solvers:
        started = perf_counter()
        solution = solve()
        runtime_seconds = perf_counter() - started
        metrics = fitness_function(SAMPLE_PROBLEM, solution)
        results[name] = metrics
        print(_format_result(name, metrics, runtime_seconds, SAMPLE_PROBLEM))

    for first, second in (
        ("Greedy baseline", "Genetic algorithm"),
        ("Greedy baseline", "Memetic algorithm"),
    ):
        candidates = [(name, results[name]) for name in (first, second)]
        feasible = [item for item in candidates if item[1].feasible]
        best_name, best_metrics = min(
            feasible or candidates,
            key=lambda item: item[1].objective,
        )
        print(
            f"Comparison: {first} vs {second} -> {best_name} is better "
            f"(objective={best_metrics.objective:.2f})"
        )
        if not feasible:
            print("  Neither result is feasible; winner has the lower penalty.")


if __name__ == "__main__":
    main()
