"""Reproduce the GA/MA experiment CSV files and performance SVG plots."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from time import perf_counter

from ev_routing.Algorithms import (
    GeneticConfig,
    genetic_search,
    greedy_solution,
    memetic_search,
)
from ev_routing.gui.sample_data import make_sample_problem
from ev_routing.solver import fitness_function


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def run_algorithm(algorithm, problem, config, seed):
    started = perf_counter()
    if algorithm == "Greedy":
        solution = greedy_solution(problem)
    elif algorithm == "GA":
        solution = genetic_search(problem, config, seed=seed)
    else:
        solution = memetic_search(problem, config, seed=seed)
    runtime = perf_counter() - started
    metrics = fitness_function(problem, solution)
    return metrics.objective, metrics.feasible, runtime


def write_run_csv(rows):
    fieldnames = (
        "suite",
        "variant",
        "algorithm",
        "customers",
        "fleet_size",
        "instance_seed",
        "seed",
        "population_size",
        "generations",
        "parent_selection",
        "crossover_method",
        "mutation_method",
        "survivor_selection",
        "elite_count",
        "crossover_rate",
        "mutation_rate",
        "local_search_checks",
        "objective",
        "feasible",
        "runtime_seconds",
    )
    with (RESULTS_DIR / "experiment_runs.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(rows):
    fieldnames = (
        "suite",
        "variant",
        "algorithm",
        "customers",
        "runs",
        "feasible_rate",
        "objective_mean",
        "objective_median",
        "objective_std",
        "runtime_mean_seconds",
    )
    with (RESULTS_DIR / "experiment_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(run_rows):
    grouped = {}
    for row in run_rows:
        key = (
            row["suite"],
            row["variant"],
            row["algorithm"],
            row["customers"],
        )
        grouped.setdefault(key, []).append(row)

    summaries = []
    for key, group in sorted(grouped.items()):
        objectives = [row["objective"] for row in group]
        summaries.append(
            {
                "suite": key[0],
                "variant": key[1],
                "algorithm": key[2],
                "customers": key[3],
                "runs": len(group),
                "feasible_rate": sum(row["feasible"] for row in group) / len(group),
                "objective_mean": statistics.fmean(objectives),
                "objective_median": statistics.median(objectives),
                "objective_std": (
                    statistics.pstdev(objectives)
                    if len(objectives) > 1
                    else 0.0
                ),
                "runtime_mean_seconds": statistics.fmean(
                    row["runtime_seconds"] for row in group
                ),
            }
        )
    return summaries


def mean_generation_rows(generation_histories):
    generations = sorted(
        generation
        for histories in generation_histories.values()
        for history in histories
        for generation in history
    )
    if not generations:
        return {}

    final = {}
    for algorithm, histories in generation_histories.items():
        for generation in range(max(generations) + 1):
            values = [
                history[generation]
                for history in histories
                if generation in history
            ]
            if values:
                final.setdefault(algorithm, {})[generation] = statistics.fmean(values)
    return final


def write_generation_csv(means):
    with (RESULTS_DIR / "generation_means.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("algorithm", "generation", "mean_best_objective"))
        for algorithm in ("GA", "MA"):
            for generation, objective in sorted(means.get(algorithm, {}).items()):
                writer.writerow((algorithm, generation, objective))


def write_svg(path, title, means, color):
    width, height = 840, 480
    left, right, top, bottom = 90, 800, 70, 400
    points = sorted(means.items())
    if not points:
        return
    values = [objective for _, objective in points]
    low, high = min(values), max(values)
    padding = max((high - low) * 0.08, abs(high) * 0.02, 1.0)
    low -= padding
    high += padding
    maximum_generation = max(generation for generation, _ in points)

    def coordinate(generation, objective):
        x = left + (right - left) * generation / max(1, maximum_generation)
        y = bottom - (bottom - top) * (objective - low) / (high - low)
        return x, y

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="420.0" y="32" text-anchor="middle" '
        f'font-family="sans-serif" font-size="20" font-weight="bold">'
        f"{title}</text>",
        '<g font-family="sans-serif" fill="#263746">',
    ]
    for index in range(5):
        fraction = index / 4
        y = top + (bottom - top) * fraction
        value = high - (high - low) * fraction
        lines.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" '
            'stroke="#e5eaf0"/>'
        )
        lines.append(
            f'<text x="78" y="{y + 5:.2f}" text-anchor="end" '
            f'font-size="13">{value:.1f}</text>'
        )
    lines.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
        'stroke="#526273"/>'
    )
    lines.append(
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
        'stroke="#526273"/>'
    )
    polyline = " ".join(
        f"{coordinate(generation, objective)[0]:.2f},"
        f"{coordinate(generation, objective)[1]:.2f}"
        for generation, objective in points
    )
    lines.append(
        f'<polyline points="{polyline}" fill="none" stroke="{color}" '
        'stroke-width="3"/>'
    )
    lines.append(
        f'<text x="445.0" y="462" text-anchor="middle" font-size="14">'
        'Generation</text>'
    )
    lines.append(
        f'<text x="20" y="235.0" text-anchor="middle" font-size="14" '
        'transform="rotate(-90 20 235.0)">Mean best objective</text>'
    )
    lines.append(
        f'<text x="{left}" y="424" text-anchor="start" '
        f'font-size="12">0</text>'
    )
    lines.append(
        f'<text x="{right}" y="424" text-anchor="end" '
        f'font-size="12">{maximum_generation}</text>'
    )
    lines.append("</g></svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def base_row(suite, variant, algorithm, customers, fleet_size, instance_seed,
             seed, config):
    return {
        "suite": suite,
        "variant": variant,
        "algorithm": algorithm,
        "customers": customers,
        "fleet_size": fleet_size,
        "instance_seed": instance_seed,
        "seed": seed,
        "population_size": config.population_size,
        "generations": config.generations,
        "parent_selection": (
            "tournament"
            if config.parent_selection == "Tournament"
            else "rank_roulette"
        ),
        "crossover_method": config.crossover_method.lower(),
        "mutation_method": config.mutation_method.lower(),
        "survivor_selection": (
            "elitist"
            if config.survivor_selection == "Elitism"
            else "generational"
        ),
        "elite_count": config.elite_count,
        "crossover_rate": config.crossover_rate,
        "mutation_rate": config.mutation_rate,
        "local_search_checks": config.local_search_checks,
    }


def run_comparison(runs_per_group):
    rows = []
    histories = {"GA": [], "MA": []}
    configurations = ((6, 6), (12, 4), (24, 6))

    for customers, fleet_size in configurations:
        instance_seed = customers * 1000 + 6
        problem = make_sample_problem(
            customers,
            4,
            fleet_size,
            randomize_vehicles=False,
        )
        config = GeneticConfig(
            population_size=32,
            generations=50,
            crossover_rate=0.8,
            mutation_rate=0.25,
            elite_count=2,
            tournament_size=3,
            local_search_checks=12,
        )
        for run_number in range(runs_per_group):
            seed = 100 + run_number
            for algorithm in ("Greedy", "GA", "MA"):
                row = base_row(
                    "algorithm_comparison",
                    "default_config",
                    algorithm,
                    customers,
                    fleet_size,
                    instance_seed,
                    seed,
                    config,
                )
                objective, feasible, runtime = run_algorithm(
                    algorithm,
                    problem,
                    config,
                    seed,
                )
                row["objective"] = objective
                row["feasible"] = feasible
                row["runtime_seconds"] = runtime
                rows.append(row)

            for algorithm in ("GA", "MA"):
                history = {}

                def record(generation, objective):
                    history[generation] = objective

                if algorithm == "GA":
                    solution = genetic_search(
                        problem,
                        config,
                        seed=seed,
                        progress_callback=record,
                    )
                else:
                    solution = memetic_search(
                        problem,
                        config,
                        seed=seed,
                        progress_callback=record,
                    )
                fitness_function(problem, solution)
                histories[algorithm].append(history)
    return rows, histories


def run_sensitivity(runs_per_group):
    rows = []
    problem = make_sample_problem(
        12,
        4,
        4,
        randomize_vehicles=False,
    )
    variants = {
        "operator_baseline": GeneticConfig(
            population_size=32,
            generations=50,
        ),
        "parent_rank_roulette": GeneticConfig(
            population_size=32,
            generations=50,
            parent_selection="Rank roulette",
        ),
        "crossover_pmx": GeneticConfig(
            population_size=32,
            generations=50,
            crossover_method="PMX",
        ),
        "mutation_inversion": GeneticConfig(
            population_size=32,
            generations=50,
            mutation_method="Inversion",
        ),
        "survivor_generational": GeneticConfig(
            population_size=32,
            generations=50,
            survivor_selection="Generational",
            elite_count=0,
        ),
        "population_16": GeneticConfig(
            population_size=16,
            generations=50,
        ),
        "population_64": GeneticConfig(
            population_size=64,
            generations=50,
        ),
        "generations_25": GeneticConfig(
            population_size=32,
            generations=25,
        ),
        "generations_100": GeneticConfig(
            population_size=32,
            generations=100,
        ),
        "local_search_checks_0": GeneticConfig(
            population_size=32,
            generations=50,
            local_search_checks=0,
        ),
        "local_search_checks_6": GeneticConfig(
            population_size=32,
            generations=50,
            local_search_checks=6,
        ),
        "local_search_checks_24": GeneticConfig(
            population_size=32,
            generations=50,
            local_search_checks=24,
        ),
    }

    for variant, config in variants.items():
        for run_number in range(runs_per_group):
            seed = 200 + run_number
            for algorithm in ("GA", "MA"):
                row = base_row(
                    "sensitivity",
                    variant,
                    algorithm,
                    12,
                    4,
                    7012,
                    seed,
                    config,
                )
                objective, feasible, runtime = run_algorithm(
                    algorithm,
                    problem,
                    config,
                    seed,
                )
                row["objective"] = objective
                row["feasible"] = feasible
                row["runtime_seconds"] = runtime
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Run reproducible EV routing experiments.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of runs in each algorithm comparison group.",
    )
    parser.add_argument(
        "--sensitivity-runs",
        type=int,
        default=3,
        help="Number of runs in each sensitivity variant.",
    )
    args = parser.parse_args()
    if args.runs < 1 or args.sensitivity_runs < 1:
        parser.error("Run counts must be positive.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_rows, histories = run_comparison(args.runs)
    sensitivity_rows = run_sensitivity(args.sensitivity_runs)
    run_rows = comparison_rows + sensitivity_rows
    write_run_csv(run_rows)
    write_summary_csv(summary_rows(run_rows))

    means = mean_generation_rows(histories)
    write_generation_csv(means)
    write_svg(
        RESULTS_DIR / "ga_performance.svg",
        "GA mean best-so-far objective",
        means.get("GA", {}),
        "#2878b5",
    )
    write_svg(
        RESULTS_DIR / "ma_performance.svg",
        "MA mean best-so-far objective",
        means.get("MA", {}),
        "#8e44ad",
    )

    print(f"Wrote {len(run_rows)} experiment rows to results/experiment_runs.csv")
    print("Wrote experiment_summary.csv and generation_means.csv")
    print("Wrote ga_performance.svg and ma_performance.svg")


if __name__ == "__main__":
    main()
