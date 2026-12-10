"""Memetic search with battery-feasible 2-opt local refinement."""

from __future__ import annotations

import random
from typing import Callable

from ..models import RoutingProblem, Solution
from ..solver import evaluate_solution
from .genetic import GeneticConfig, _search


def _two_opt_improvement(
    problem: RoutingProblem,
    solution: Solution,
    checks: int,
    rng: random.Random,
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


def memetic_search(
    problem: RoutingProblem,
    config: GeneticConfig = GeneticConfig(),
    seed: int = 7,
    progress_callback: Callable[[int, float], None] | None = None,
) -> Solution:
    """Run genetic search with battery-feasible 2-opt local refinement."""
    return _search(
        problem,
        config,
        seed,
        local_search=_two_opt_improvement,
        progress_callback=progress_callback,
    )
