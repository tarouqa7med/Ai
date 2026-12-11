"""Memetic EV routing algorithm."""

from typing import Callable

from ..models import RoutingProblem, Solution
from .genetic import GeneticConfig, _search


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
