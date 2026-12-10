"""Genetic search for EV delivery routes."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable

from ..models import RoutingProblem, Solution
from ..solver import evaluate_solution
from .greedy import greedy_solution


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


def _search(
    problem: RoutingProblem,
    config: GeneticConfig,
    seed: int,
    local_search: Callable[
        [RoutingProblem, Solution, int, random.Random], Solution
    ] | None = None,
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

    for generation in range(1, config.generations + 1):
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
            if local_search is not None and rng.random() < 0.2:
                child = local_search(
                    problem, child, config.local_search_checks, rng
                )
            next_population.append(child)
        population = next_population
        scores = [evaluate_solution(problem, solution).objective for solution in population]
        if progress_callback is not None:
            progress_callback(generation, min(scores))

    best_index = min(range(len(population)), key=lambda index: scores[index])
    best = population[best_index]
    if local_search is not None:
        best = local_search(
            problem, best, config.local_search_checks * 4, rng
        )
        if progress_callback is not None:
            progress_callback(
                config.generations,
                evaluate_solution(problem, best).objective,
            )
    return best


def genetic_search(
    problem: RoutingProblem,
    config: GeneticConfig = GeneticConfig(),
    seed: int = 7,
    progress_callback: Callable[[int, float], None] | None = None,
) -> Solution:
    """Search delivery order and charging stops with a genetic algorithm."""
    return _search(problem, config, seed, progress_callback=progress_callback)
