"""Tkinter interface for the EV routing example."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk
from collections import defaultdict
from math import hypot
from time import monotonic, perf_counter
from typing import Callable

from ..Algorithms import (
    GeneticConfig,
    genetic_search,
    greedy_solution,
    memetic_search,
)
from ..models import RouteMetrics, RoutingProblem, Solution
from .sample_data import MAX_CUSTOMERS, SAMPLE_PROBLEM, make_sample_problem
from ..solver import fitness_function


def _quadratic_path(
    start: tuple[float, float],
    control: tuple[float, float],
    end: tuple[float, float],
    samples: int = 12,
) -> list[tuple[float, float]]:
    points = []
    for index in range(samples + 1):
        progress = index / samples
        inverse = 1.0 - progress
        x = inverse * inverse * start[0] + 2 * inverse * progress * control[0] + progress * progress * end[0]
        y = inverse * inverse * start[1] + 2 * inverse * progress * control[1] + progress * progress * end[1]
        points.append((x, y))
    return points


def _route_segment_path(
    start: tuple[float, float],
    end: tuple[float, float],
    canonical_start: tuple[float, float],
    canonical_end: tuple[float, float],
    lane_index: int,
    lane_count: int,
) -> list[tuple[float, float]]:
    if lane_count < 2:
        return [start, end]

    delta_x = canonical_end[0] - canonical_start[0]
    delta_y = canonical_end[1] - canonical_start[1]
    length = hypot(delta_x, delta_y)
    if length == 0:
        return [start, end]

    max_offset = min(8.0, length * 0.08)
    lane_offset = ((2 * lane_index / (lane_count - 1)) - 1) * max_offset
    control = (
        (canonical_start[0] + canonical_end[0]) / 2 - delta_y / length * lane_offset,
        (canonical_start[1] + canonical_end[1]) / 2 + delta_x / length * lane_offset,
    )
    return _quadratic_path(start, control, end)


def _point_along_path(
    path: list[tuple[float, float]],
    progress: float,
) -> tuple[float, float]:
    if progress <= 0:
        return path[0]
    if progress >= 1:
        return path[-1]
    if len(path) == 1:
        return path[0]

    lengths = [
        hypot(end[0] - start[0], end[1] - start[1])
        for start, end in zip(path, path[1:])
    ]
    total_length = sum(lengths)
    if total_length == 0:
        return path[-1]

    remaining = progress * total_length
    for (start, end), segment_length in zip(zip(path, path[1:]), lengths):
        if remaining <= segment_length:
            fraction = remaining / segment_length if segment_length else 0.0
            return (
                start[0] + (end[0] - start[0]) * fraction,
                start[1] + (end[1] - start[1]) * fraction,
            )
        remaining -= segment_length
    return path[-1]


def _visible_performance_points(
    history: dict[int, float],
    progress: float,
) -> list[tuple[float, float]]:
    points = sorted(history.items())
    if not points:
        return []

    fraction = min(1.0, max(0.0, progress))
    start, end = points[0][0], points[-1][0]
    target = start + (end - start) * fraction
    visible: list[tuple[float, float]] = []
    for generation, objective in points:
        if generation <= target:
            visible.append((float(generation), objective))
            continue
        if visible:
            previous_generation, previous_objective = visible[-1]
            if target > previous_generation:
                fraction_between = (
                    (target - previous_generation)
                    / (generation - previous_generation)
                )
                interpolated = previous_objective + (
                    objective - previous_objective
                ) * fraction_between
                visible.append((target, interpolated))
        break
    return visible


class RoutingWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("EV Fleet Routing")
        self.root.geometry("1050x700")
        self.root.minsize(900, 600)

        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)

        controls = ttk.LabelFrame(outer, text="Routing settings", padding=10)
        controls.pack(fill="x")

        ttk.Label(controls, text="Algorithm").grid(row=0, column=0, padx=(0, 6), pady=4)
        self.algorithm = tk.StringVar(value="Memetic")
        ttk.Combobox(
            controls,
            textvariable=self.algorithm,
            values=("Greedy", "Genetic", "Memetic", "Compare all"),
            state="readonly",
            width=16,
        ).grid(row=0, column=1, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Population").grid(row=0, column=2, padx=(0, 6), pady=4)
        self.population = tk.IntVar(value=48)
        ttk.Spinbox(
            controls,
            from_=4,
            to=300,
            textvariable=self.population,
            width=8,
        ).grid(row=0, column=3, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Generations").grid(row=0, column=4, padx=(0, 6), pady=4)
        self.generations = tk.IntVar(value=100)
        ttk.Spinbox(
            controls,
            from_=1,
            to=1000,
            textvariable=self.generations,
            width=8,
        ).grid(row=0, column=5, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Seed").grid(row=0, column=6, padx=(0, 6), pady=4)
        self.seed = tk.IntVar(value=7)
        ttk.Spinbox(
            controls,
            from_=0,
            to=999999,
            textvariable=self.seed,
            width=8,
        ).grid(row=0, column=7, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Crossover").grid(row=1, column=0, padx=(0, 6), pady=4)
        self.crossover_rate = tk.DoubleVar(value=0.25)
        ttk.Spinbox(
            controls,
            from_=0.0,
            to=1.0,
            increment=0.05,
            textvariable=self.crossover_rate,
            width=8,
        ).grid(row=1, column=1, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Mutation").grid(row=1, column=2, padx=(0, 6), pady=4)
        self.mutation_rate = tk.DoubleVar(value=0.05)
        ttk.Spinbox(
            controls,
            from_=0.0,
            to=1.0,
            increment=0.05,
            textvariable=self.mutation_rate,
            width=8,
        ).grid(row=1, column=3, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Vehicles").grid(row=1, column=4, padx=(0, 6), pady=4)
        self.vehicles = tk.IntVar(value=SAMPLE_PROBLEM.fleet_size)
        ttk.Spinbox(
            controls,
            from_=1,
            to=MAX_CUSTOMERS,
            textvariable=self.vehicles,
            width=8,
        ).grid(row=1, column=5, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Customers").grid(row=1, column=6, padx=(0, 6), pady=4)
        self.customers = tk.IntVar(value=len(SAMPLE_PROBLEM.deliveries))
        ttk.Spinbox(
            controls,
            from_=1,
            to=MAX_CUSTOMERS,
            textvariable=self.customers,
            width=8,
        ).grid(row=1, column=7, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Charging stations").grid(
            row=2, column=0, padx=(0, 6), pady=4
        )
        self.stations = tk.IntVar(value=len(SAMPLE_PROBLEM.stations))
        ttk.Spinbox(
            controls,
            from_=0,
            to=len(SAMPLE_PROBLEM.stations),
            textvariable=self.stations,
            width=8,
        ).grid(row=2, column=1, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Random").grid(
            row=2, column=2, padx=(0, 6), pady=4
        )
        self.random_vehicles = tk.StringVar(value="Off")
        ttk.Combobox(
            controls,
            textvariable=self.random_vehicles,
            values=("On", "Off"),
            state="readonly",
            width=8,
        ).grid(row=2, column=3, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Parent selection").grid(
            row=2, column=4, padx=(0, 6), pady=4
        )
        self.parent_selection = tk.StringVar(value="Tournament")
        ttk.Combobox(
            controls,
            textvariable=self.parent_selection,
            values=("Tournament", "Rank roulette"),
            state="readonly",
            width=16,
        ).grid(row=2, column=5, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Tournament size").grid(
            row=2, column=6, padx=(0, 6), pady=4
        )
        self.tournament_size = tk.IntVar(value=3)
        ttk.Spinbox(
            controls,
            from_=1,
            to=300,
            textvariable=self.tournament_size,
            width=8,
        ).grid(row=2, column=7, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Crossover method").grid(
            row=3, column=0, padx=(0, 6), pady=4
        )
        self.crossover_method = tk.StringVar(value="OX1")
        ttk.Combobox(
            controls,
            textvariable=self.crossover_method,
            values=("OX1", "PMX"),
            state="readonly",
            width=12,
        ).grid(row=3, column=1, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Mutation method").grid(
            row=3, column=2, padx=(0, 6), pady=4
        )
        self.mutation_method = tk.StringVar(value="Swap")
        ttk.Combobox(
            controls,
            textvariable=self.mutation_method,
            values=("Swap", "Inversion"),
            state="readonly",
            width=12,
        ).grid(row=3, column=3, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Survivor selection").grid(
            row=3, column=4, padx=(0, 6), pady=4
        )
        self.survivor_selection = tk.StringVar(value="Elitism")
        ttk.Combobox(
            controls,
            textvariable=self.survivor_selection,
            values=("Elitism", "Generational"),
            state="readonly",
            width=14,
        ).grid(row=3, column=5, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Elite count").grid(
            row=3, column=6, padx=(0, 6), pady=4
        )
        self.elite_count = tk.IntVar(value=2)
        ttk.Spinbox(
            controls,
            from_=0,
            to=299,
            textvariable=self.elite_count,
            width=8,
        ).grid(row=3, column=7, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Local search checks").grid(
            row=4, column=0, padx=(0, 6), pady=4
        )
        self.local_search_checks = tk.IntVar(value=12)
        ttk.Spinbox(
            controls,
            from_=0,
            to=1000,
            textvariable=self.local_search_checks,
            width=8,
        ).grid(row=4, column=1, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Local search").grid(
            row=4, column=2, padx=(0, 6), pady=4
        )
        self.local_search_method = tk.StringVar(value="2-opt")
        ttk.Combobox(
            controls,
            textvariable=self.local_search_method,
            values=("2-opt", "3-opt"),
            state="readonly",
            width=10,
        ).grid(row=4, column=3, padx=(0, 16), pady=4)

        self.run_button = ttk.Button(
            controls, text="Run routing", command=self.start_run
        )
        self.run_button.grid(row=1, column=8, padx=(16, 0), pady=4)

        workspace = ttk.Frame(outer)
        workspace.pack(fill="both", expand=True, pady=(10, 0))
        self.workspace_canvas = tk.Canvas(workspace, highlightthickness=0)
        workspace_scrollbar = ttk.Scrollbar(
            workspace,
            orient="vertical",
            command=self.workspace_canvas.yview,
        )
        self.workspace_canvas.configure(yscrollcommand=workspace_scrollbar.set)
        self.workspace_canvas.pack(side="left", fill="both", expand=True)
        workspace_scrollbar.pack(side="right", fill="y")
        self.workspace_content = ttk.Frame(self.workspace_canvas)
        self.workspace_window = self.workspace_canvas.create_window(
            (0, 0),
            window=self.workspace_content,
            anchor="nw",
        )
        self.workspace_content.bind(
            "<Configure>",
            lambda _event: self.workspace_canvas.configure(
                scrollregion=self.workspace_canvas.bbox("all")
            ),
        )
        self.workspace_canvas.bind(
            "<Configure>",
            lambda event: self.workspace_canvas.itemconfigure(
                self.workspace_window,
                width=event.width,
            ),
        )
        self.root.bind_all("<MouseWheel>", self.scroll_workspace, add="+")
        self.root.bind_all("<Button-4>", self.scroll_workspace, add="+")
        self.root.bind_all("<Button-5>", self.scroll_workspace, add="+")

        content = ttk.Panedwindow(self.workspace_content, orient="horizontal")
        content.pack(fill="x", expand=False)

        maps_panel = ttk.Frame(content)
        self.map_canvas = tk.Canvas(
            maps_panel,
            width=600,
            height=420,
            bg="#f7f9fc",
            highlightthickness=1,
            highlightbackground="#ccd4df",
        )
        horizontal_scroll = ttk.Scrollbar(
            maps_panel,
            orient="horizontal",
            command=self.map_canvas.xview,
        )
        self.map_canvas.configure(xscrollcommand=horizontal_scroll.set)
        self.map_canvas.pack(fill="both", expand=True)
        horizontal_scroll.pack(fill="x")
        content.add(maps_panel, weight=3)

        results_panel = ttk.Frame(content)
        self.results = tk.Text(
            results_panel,
            width=44,
            height=30,
            wrap="word",
            font=("Consolas", 10),
            padx=10,
            pady=8,
        )
        self.results.pack(fill="both", expand=True)
        result_buttons = ttk.Frame(results_panel)
        result_buttons.pack(anchor="e", pady=(6, 0))
        ttk.Button(
            result_buttons,
            text="Copy all results",
            command=self.copy_all_results,
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            result_buttons,
            text="Repeat animations",
            command=self.repeat_animations,
        ).pack(side="left")
        content.add(results_panel, weight=2)

        performance_panel = ttk.LabelFrame(
            self.workspace_content,
            text="Performance by generation (lower objective is better)",
            padding=8,
        )
        performance_panel.pack(fill="x", expand=False, pady=(10, 0))
        self.performance_canvas = tk.Canvas(
            performance_panel,
            height=280,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#ccd4df",
        )
        self.performance_canvas.pack(fill="x", expand=True)
        self.performance_canvas.bind(
            "<Configure>",
            lambda _event: self.draw_performance_chart(),
        )
        self._performance_baseline: float | None = None
        self._performance_histories: dict[str, dict[int, float]] = {}
        self._performance_progress: dict[str, float] | None = None

        self.results_context_menu = tk.Menu(self.root, tearoff=0)
        self.results_context_menu.add_command(
            label="Copy",
            command=self.copy_selected_results,
        )
        self.results.bind("<Button-3>", self.show_results_context_menu)

        self.status = tk.StringVar(value="Ready")
        ttk.Label(outer, textvariable=self.status, anchor="w").pack(fill="x", pady=(8, 0))

        self.current_problem = SAMPLE_PROBLEM
        self.current_routes: tuple[tuple[str, ...], ...] | None = None
        self.map_zoom = 1.0
        self.map_offset_x = 0.0
        self.map_offset_y = 0.0
        self._pan_last_x: float | None = None
        self._pan_last_y: float | None = None
        self._route_paths: list[list[tuple[float, float]]] = []
        self._vehicle_items: list[tuple[int, ...]] = []
        self._animation_active = False
        self._show_vehicle_markers = False
        self._animation_started_at: float | None = None
        self._animation_durations: list[float] = []
        self._animation_after_id: str | None = None
        self._sequence_after_id: str | None = None
        self._animation_sequence: list[
            tuple[str, tuple[tuple[str, ...], ...], tuple[float, ...]]
        ] = []
        self._animation_sequence_index = 0
        self._comparison_entries: list[
            tuple[str, tuple[tuple[str, ...], ...], tuple[float, ...]]
        ] = []
        self._comparison_route_paths: list[list[list[tuple[float, float]]]] = []
        self._comparison_vehicle_items: list[list[tuple[int, ...]]] = []
        self._comparison_animation_started_at: float | None = None
        self._comparison_entry_durations: list[float] = []

        self.map_canvas.bind("<Configure>", lambda _event: self.draw_problem())
        self.map_canvas.bind("<Control-MouseWheel>", self.zoom_map)
        self.map_canvas.bind("<Control-Button-4>", self.zoom_map)
        self.map_canvas.bind("<Control-Button-5>", self.zoom_map)
        self.map_canvas.bind("<ButtonPress-1>", self.start_pan)
        self.map_canvas.bind("<B1-Motion>", self.pan_map)
        self.map_canvas.bind("<ButtonRelease-1>", self.stop_pan)
        self.draw_problem()
        self.draw_performance_chart()

    def scroll_workspace(self, event: tk.Event) -> str | None:
        if getattr(event, "state", 0) & 0x0004:
            return None

        pointer_x = self.workspace_canvas.winfo_rootx()
        pointer_y = self.workspace_canvas.winfo_rooty()
        if not (
            pointer_x <= event.x_root < pointer_x + self.workspace_canvas.winfo_width()
            and pointer_y <= event.y_root < pointer_y + self.workspace_canvas.winfo_height()
        ):
            return None

        if getattr(event, "num", None) == 4:
            units = -1
        elif getattr(event, "num", None) == 5:
            units = 1
        else:
            delta = getattr(event, "delta", 0)
            if not delta:
                return None
            units = -1 if delta > 0 else 1
        self.workspace_canvas.yview_scroll(units, "units")
        return "break"

    def draw_performance_chart(self) -> None:
        canvas = self.performance_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 360)
        height = max(canvas.winfo_height(), 240)
        left, right, top, bottom = 72, width - 24, 58, height - 48

        if self._performance_baseline is None:
            canvas.create_text(
                width / 2,
                height / 2,
                text="Run an algorithm to compare its objective with Greedy.",
                fill="#526273",
            )
            return

        plotted_values = [self._performance_baseline]
        for history in self._performance_histories.values():
            plotted_values.extend(history.values())
        if not self._performance_histories:
            plotted_values.append(self._performance_baseline)

        generations = max(
            (max(history, default=0) for history in self._performance_histories.values()),
            default=1,
        ) or 1
        low, high = min(plotted_values), max(plotted_values)
        padding = max((high - low) * 0.08, abs(high) * 0.02, 1.0)
        low -= padding
        high += padding

        def point(generation: float, objective: float) -> tuple[float, float]:
            x = left + (right - left) * generation / generations
            y = bottom - (bottom - top) * (objective - low) / (high - low)
            return x, y

        canvas.create_text(
            left,
            15,
            anchor="w",
            text="Best objective",
            fill="#263746",
            font=("TkDefaultFont", 10, "bold"),
        )
        colors = {
            "Genetic algorithm": "#2878b5",
            "Memetic algorithm": "#8e44ad",
        }
        legend_y = 38
        legend_x = left
        legend_items = [
            ("Greedy baseline", "#2e8b57", True),
            *(
                (name.replace(" algorithm", ""), colors.get(name, "#d35400"), False)
                for name in self._performance_histories
            ),
        ]
        for label, color, dashed in legend_items:
            canvas.create_line(
                legend_x,
                legend_y,
                legend_x + 20,
                legend_y,
                fill=color,
                width=2,
                dash=(5, 3) if dashed else (),
            )
            canvas.create_text(
                legend_x + 25,
                legend_y,
                anchor="w",
                text=label,
                fill=color,
            )
            legend_x += 130
        canvas.create_line(left, top, left, bottom, fill="#526273")
        canvas.create_line(left, bottom, right, bottom, fill="#526273")

        for index in range(5):
            fraction = index / 4
            y = top + (bottom - top) * fraction
            value = high - (high - low) * fraction
            canvas.create_line(left, y, right, y, fill="#e5eaf0")
            canvas.create_text(
                left - 8,
                y,
                text=f"{value:.1f}",
                anchor="e",
                fill="#526273",
            )

        performance_progress = self._performance_progress or {}
        baseline_progress = performance_progress.get("Greedy baseline", 1.0)
        baseline_x, baseline_y = point(
            generations * baseline_progress,
            self._performance_baseline,
        )
        canvas.create_line(
            left,
            baseline_y,
            baseline_x,
            baseline_y,
            fill="#2e8b57",
            width=2,
            dash=(5, 3),
        )
        canvas.create_oval(
            baseline_x - 4,
            baseline_y - 4,
            baseline_x + 4,
            baseline_y + 4,
            fill="#2e8b57",
            outline="#2e8b57",
        )
        for name, history in self._performance_histories.items():
            visible_points = _visible_performance_points(
                history,
                performance_progress.get(name, 1.0),
            )
            coordinates = [
                coordinate
                for generation, objective in visible_points
                for coordinate in point(generation, objective)
            ]
            color = colors.get(name, "#d35400")
            if len(coordinates) >= 4:
                canvas.create_line(
                    *coordinates,
                    fill=color,
                    width=2,
                    smooth=True,
                )
            if coordinates:
                marker_x, marker_y = coordinates[-2:]
                canvas.create_oval(
                    marker_x - 4,
                    marker_y - 4,
                    marker_x + 4,
                    marker_y + 4,
                    fill=color,
                    outline=color,
                )
        canvas.create_text(
            left,
            bottom + 22,
            text="Generation 0",
            anchor="w",
            fill="#526273",
        )
        canvas.create_text(
            right,
            bottom + 22,
            text=f"Generation {generations}",
            anchor="e",
            fill="#526273",
        )

    def _update_performance_progress(self, progress: list[float]) -> None:
        self._performance_progress = {}
        for index, entry in enumerate(self._comparison_entries):
            if index < len(progress):
                self._performance_progress[entry[0]] = progress[index]
        self.draw_performance_chart()

    def _draw_comparison_maps(
        self,
        canvas: tk.Canvas,
        problem: RoutingProblem,
        progress: list[float] | None,
    ) -> None:
        slot_width = 520
        height = max(canvas.winfo_height(), 420)
        canvas.configure(
            scrollregion=(
                min(0, self.map_offset_x),
                min(0, self.map_offset_y),
                max(
                    canvas.winfo_width(),
                    slot_width * len(self._comparison_entries) * self.map_zoom
                    + self.map_offset_x,
                ),
                max(
                    canvas.winfo_height(),
                    height * self.map_zoom + self.map_offset_y,
                ),
            )
        )
        self._comparison_route_paths = []
        self._comparison_vehicle_items = []

        nodes = [problem.depot, *problem.deliveries, *problem.stations]
        xs = [node.x for node in nodes]
        ys = [node.y for node in nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        width = slot_width - 40
        pad = 36

        for entry_index, (name, routes, _) in enumerate(self._comparison_entries):
            left = entry_index * slot_width
            canvas.create_text(
                (left + 20) * self.map_zoom + self.map_offset_x,
                18 * self.map_zoom + self.map_offset_y,
                anchor="w",
                text=name,
                font=("Segoe UI", 11, "bold"),
            )

            lookup = {
                node.id: node
                for node in (problem.depot, *problem.deliveries, *problem.stations)
            }

            def point(node: object) -> tuple[float, float]:
                span_x = max(max_x - min_x, 1.0)
                span_y = max(max_y - min_y, 1.0)
                x = (
                    left + pad + ((node.x - min_x) / span_x) * (width - 2 * pad)
                ) * self.map_zoom + self.map_offset_x
                y = (
                    pad + ((max_y - node.y) / span_y) * (height - 2 * pad)
                ) * self.map_zoom + self.map_offset_y
                return x, y

            segment_counts: dict[tuple[str, str], int] = defaultdict(int)
            for route in routes:
                for start_id, end_id in zip(route, route[1:]):
                    segment_counts[tuple(sorted((start_id, end_id)))] += 1
            segment_occurrences: dict[tuple[str, str], int] = defaultdict(int)
            slot_paths: list[list[tuple[float, float]]] = []
            slot_vehicle_items: list[tuple[int, ...]] = []

            for route_index, route in enumerate(routes):
                color = problem.vehicles[route_index].color
                path: list[tuple[float, float]] = []
                for start_id, end_id in zip(route, route[1:]):
                    start = point(lookup[start_id])
                    end = point(lookup[end_id])
                    segment_key = tuple(sorted((start_id, end_id)))
                    occurrence = segment_occurrences[segment_key]
                    segment_occurrences[segment_key] += 1
                    segment_count = segment_counts[segment_key]
                    segment_points = [start, end]
                    if segment_count > 1:
                        segment_points = _route_segment_path(
                            start,
                            end,
                            point(lookup[segment_key[0]]),
                            point(lookup[segment_key[1]]),
                            occurrence,
                            segment_count,
                        )
                    canvas.create_line(
                        *(coordinate for item in segment_points for coordinate in item),
                        fill=color,
                        width=3,
                        arrow=tk.LAST,
                    )
                    if path:
                        path.extend(segment_points[1:])
                    else:
                        path.extend(segment_points)
                slot_paths.append(path)

            for station in problem.stations:
                x, y = point(station)
                canvas.create_oval(x - 9, y - 9, x + 9, y + 9, fill="#f4c95d", outline="#9a7413")
                canvas.create_text(x, y - 16, text=station.id, font=("Segoe UI", 9, "bold"))
            for delivery in problem.deliveries:
                x, y = point(delivery)
                canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill="#4cae74", outline="#28623d")
                canvas.create_text(x, y + 16, text=delivery.id, font=("Segoe UI", 9, "bold"))
            x, y = point(problem.depot)
            canvas.create_rectangle(x - 10, y - 10, x + 10, y + 10, fill="#2f80ed", outline="#174a8a")
            canvas.create_text(x, y - 18, text="DEPOT", font=("Segoe UI", 9, "bold"))

            entry_progress = (
                progress[entry_index]
                if progress is not None and entry_index < len(progress)
                else [1.0] * len(slot_paths)
            )
            if isinstance(entry_progress, float):
                marker_progress = [entry_progress] * len(slot_paths)
            else:
                marker_progress = entry_progress
            for route_index, path in enumerate(slot_paths):
                if not path:
                    continue
                marker_progress_value = (
                    marker_progress[route_index]
                    if route_index < len(marker_progress)
                    else 1.0
                )
                marker_x, marker_y = _point_along_path(path, marker_progress_value)
                color = problem.vehicles[route_index].color
                body = canvas.create_rectangle(
                    marker_x - 9, marker_y - 4, marker_x + 8, marker_y + 4,
                    fill=color,
                    outline="#17324d",
                )
                roof = canvas.create_polygon(
                    marker_x - 5, marker_y - 4,
                    marker_x - 2, marker_y - 9,
                    marker_x + 4, marker_y - 9,
                    marker_x + 7, marker_y - 4,
                    fill=color,
                    outline="#17324d",
                )
                left_wheel = canvas.create_oval(
                    marker_x - 6, marker_y + 2,
                    marker_x - 2, marker_y + 6,
                    fill="#263238",
                    outline="",
                )
                right_wheel = canvas.create_oval(
                    marker_x + 3, marker_y + 2,
                    marker_x + 7, marker_y + 6,
                    fill="#263238",
                    outline="",
                )
                slot_vehicle_items.append(
                    (body, roof, left_wheel, right_wheel)
                )

            self._comparison_route_paths.append(slot_paths)
            self._comparison_vehicle_items.append(slot_vehicle_items)

    def draw_problem(self) -> None:
        canvas = self.map_canvas
        progress = self._current_animation_progress() if self._show_vehicle_markers else None
        problem = self.current_problem
        routes = self.current_routes
        if self._comparison_entries:
            if self._show_vehicle_markers and self._comparison_animation_started_at is not None:
                elapsed = monotonic() - self._comparison_animation_started_at
                progress = [
                    min(1.0, elapsed / duration)
                    for duration in self._comparison_entry_durations
                ]
            else:
                progress = None
            canvas.delete("all")
            self._draw_comparison_maps(canvas, problem, progress)
            if self._show_vehicle_markers and progress is not None:
                self._update_performance_progress(progress)
            return
        self._cancel_animation_callback()
        self._vehicle_items = []
        canvas.delete("all")
        nodes = [problem.depot, *problem.deliveries, *problem.stations]
        xs = [node.x for node in nodes]
        ys = [node.y for node in nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        width = max(canvas.winfo_width(), 300)
        height = max(canvas.winfo_height(), 300)
        pad = 48

        def point(node: object) -> tuple[float, float]:
            span_x = max(max_x - min_x, 1.0)
            span_y = max(max_y - min_y, 1.0)
            x = (
                pad + ((node.x - min_x) / span_x) * (width - 2 * pad)
            ) * self.map_zoom + self.map_offset_x
            y = (
                pad + ((max_y - node.y) / span_y) * (height - 2 * pad)
            ) * self.map_zoom + self.map_offset_y
            return x, y

        if routes:
            lookup = {
                node.id: node
                for node in (problem.depot, *problem.deliveries, *problem.stations)
            }
            segment_counts: dict[tuple[str, str], int] = defaultdict(int)
            for route in routes:
                for start_id, end_id in zip(route, route[1:]):
                    segment_counts[tuple(sorted((start_id, end_id)))] += 1

            segment_occurrences: dict[tuple[str, str], int] = defaultdict(int)
            self._route_paths = []
            for route_index, route in enumerate(routes):
                color = problem.vehicles[route_index].color
                path: list[tuple[float, float]] = []
                for start_id, end_id in zip(route, route[1:]):
                    start = point(lookup[start_id])
                    end = point(lookup[end_id])
                    segment_key = tuple(sorted((start_id, end_id)))
                    occurrence = segment_occurrences[segment_key]
                    segment_occurrences[segment_key] += 1
                    segment_count = segment_counts[segment_key]

                    segment_points = [start, end]
                    length = hypot(end[0] - start[0], end[1] - start[1])
                    if segment_count > 1 and length > 0:
                        canonical_start = point(lookup[segment_key[0]])
                        canonical_end = point(lookup[segment_key[1]])
                        segment_points = _route_segment_path(
                            start,
                            end,
                            canonical_start,
                            canonical_end,
                            occurrence,
                            segment_count,
                        )

                    canvas.create_line(
                        *(coordinate for item in segment_points for coordinate in item),
                        fill=color,
                        width=3,
                        arrow=tk.LAST,
                    )
                    if path:
                        path.extend(segment_points[1:])
                    else:
                        path.extend(segment_points)
                self._route_paths.append(path)

        for station in problem.stations:
            x, y = point(station)
            canvas.create_oval(x - 9, y - 9, x + 9, y + 9, fill="#f4c95d", outline="#9a7413")
            canvas.create_text(x, y - 16, text=station.id, font=("Segoe UI", 9, "bold"))

        for delivery in problem.deliveries:
            x, y = point(delivery)
            canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill="#4cae74", outline="#28623d")
            canvas.create_text(x, y + 16, text=delivery.id, font=("Segoe UI", 9, "bold"))

        x, y = point(problem.depot)
        canvas.create_rectangle(x - 10, y - 10, x + 10, y + 10, fill="#2f80ed", outline="#174a8a")
        canvas.create_text(x, y - 18, text="DEPOT", font=("Segoe UI", 9, "bold"))

        if self._show_vehicle_markers and self._route_paths:
            marker_progress = (
                [1.0] * len(self._route_paths) if progress is None else progress
            )
            self._position_vehicle_markers(marker_progress)
            self._animation_active = any(value < 1.0 for value in marker_progress)
            if self._animation_active:
                self._schedule_animation()
        else:
            self._animation_active = False

    def _current_animation_progress(self) -> list[float]:
        if not self._animation_active or self._animation_started_at is None:
            return [1.0] * len(self._animation_durations)
        elapsed = monotonic() - self._animation_started_at
        return [
            min(1.0, elapsed / duration)
            for duration in self._animation_durations
        ]

    def _cancel_animation_callback(self) -> None:
        if self._animation_after_id is not None:
            self.root.after_cancel(self._animation_after_id)
            self._animation_after_id = None

    def _cancel_animation_sequence(self) -> None:
        if self._sequence_after_id is not None:
            self.root.after_cancel(self._sequence_after_id)
            self._sequence_after_id = None
        self._animation_sequence = []
        self._animation_sequence_index = 0

    def _schedule_animation(self) -> None:
        self._animation_after_id = self.root.after(30, self._animate_routes)

    def _animate_routes(self) -> None:
        self._animation_after_id = None
        if not self._animation_active:
            return
        if self._comparison_entries:
            elapsed = (
                monotonic() - self._comparison_animation_started_at
                if self._comparison_animation_started_at is not None
                else 0.0
            )
            progress = [
                min(1.0, elapsed / duration)
                for duration in self._comparison_entry_durations
            ]
            canvas = self.map_canvas
            canvas.delete("all")
            self._draw_comparison_maps(canvas, self.current_problem, progress)
            self._update_performance_progress(progress)
            if all(value >= 1.0 for value in progress):
                self._animation_active = False
            else:
                self._schedule_animation()
            return
        progress = self._current_animation_progress()
        self._position_vehicle_markers(progress)
        if all(value >= 1.0 for value in progress):
            self._animation_active = False
        else:
            self._schedule_animation()

    def _position_vehicle_markers(self, progress: list[float]) -> None:
        for route_index, path in enumerate(self._route_paths):
            if not path:
                continue
            x, y = _point_along_path(path, progress[route_index])
            color = self.current_problem.vehicles[route_index].color
            if route_index >= len(self._vehicle_items):
                body = self.map_canvas.create_rectangle(
                    x - 9, y - 4, x + 8, y + 4, fill=color, outline="#17324d"
                )
                roof = self.map_canvas.create_polygon(
                    x - 5, y - 4, x - 2, y - 9, x + 4, y - 9, x + 7, y - 4,
                    fill=color,
                    outline="#17324d",
                )
                left_wheel = self.map_canvas.create_oval(
                    x - 6, y + 2, x - 2, y + 6, fill="#263238", outline=""
                )
                right_wheel = self.map_canvas.create_oval(
                    x + 3, y + 2, x + 7, y + 6, fill="#263238", outline=""
                )
                self._vehicle_items.append(
                    (body, roof, left_wheel, right_wheel)
                )
            else:
                body, roof, left_wheel, right_wheel = self._vehicle_items[route_index]
                self.map_canvas.coords(body, x - 9, y - 4, x + 8, y + 4)
                self.map_canvas.coords(
                    roof, x - 5, y - 4, x - 2, y - 9, x + 4, y - 9, x + 7, y - 4
                )
                self.map_canvas.coords(left_wheel, x - 6, y + 2, x - 2, y + 6)
                self.map_canvas.coords(right_wheel, x + 3, y + 2, x + 7, y + 6)

    def _stop_route_animation(self) -> None:
        self._cancel_animation_callback()
        self._animation_active = False
        self._show_vehicle_markers = False
        self._animation_started_at = None
        self._animation_durations = []
        self._vehicle_items = []

    def _start_route_animation(
        self,
        route_completion_times_min: tuple[float, ...],
    ) -> None:
        self._cancel_animation_sequence()
        self._stop_route_animation()
        if not self.current_routes or not route_completion_times_min:
            return

        node_lookup = {
            node.id: node
            for node in (
                self.current_problem.depot,
                *self.current_problem.deliveries,
                *self.current_problem.stations,
            )
        }
        longest_route_km = max(
            sum(
                hypot(
                    node_lookup[end_id].x - node_lookup[start_id].x,
                    node_lookup[end_id].y - node_lookup[start_id].y,
                )
                for start_id, end_id in zip(route, route[1:])
            )
            for route in self.current_routes
        )
        total_animation_seconds = min(10.0, max(4.0, longest_route_km * 0.18))
        longest_route_time = max(max(route_completion_times_min), 1e-9)
        self._animation_durations = [
            max(
                0.75,
                total_animation_seconds * route_time / longest_route_time,
            )
            for route_time in route_completion_times_min
        ]
        self._animation_started_at = monotonic()
        self._show_vehicle_markers = True
        self._animation_active = True
        self.draw_problem()

    def zoom_map(self, event: tk.Event) -> str:
        if event.delta:
            zoom_factor = 1.1 ** (event.delta / 120)
        else:
            zoom_factor = 1.1 if event.num == 4 else 1 / 1.1

        new_zoom = min(8.0, max(0.25, self.map_zoom * zoom_factor))
        zoom_factor = new_zoom / self.map_zoom
        self.map_offset_x = event.x - (event.x - self.map_offset_x) * zoom_factor
        self.map_offset_y = event.y - (event.y - self.map_offset_y) * zoom_factor
        self.map_zoom = new_zoom
        self.draw_problem()
        return "break"

    def start_pan(self, event: tk.Event) -> None:
        self._pan_last_x = event.x
        self._pan_last_y = event.y
        self.map_canvas.configure(cursor="fleur")

    def pan_map(self, event: tk.Event) -> None:
        if self._pan_last_x is None or self._pan_last_y is None:
            return
        delta_x = event.x - self._pan_last_x
        delta_y = event.y - self._pan_last_y
        self.map_offset_x += delta_x
        self.map_offset_y += delta_y
        self._pan_last_x = event.x
        self._pan_last_y = event.y
        self.draw_problem()

    def stop_pan(self, _event: tk.Event) -> None:
        self._pan_last_x = None
        self._pan_last_y = None
        self.map_canvas.configure(cursor="")

    def start_run(self) -> None:
        try:
            population = int(self.population.get())
            generations = int(self.generations.get())
            seed = int(self.seed.get())
            vehicles = int(self.vehicles.get())
            customers = int(self.customers.get())
            stations = int(self.stations.get())
            crossover_rate = float(self.crossover_rate.get())
            mutation_rate = float(self.mutation_rate.get())
            tournament_size = int(self.tournament_size.get())
            elite_count = int(self.elite_count.get())
            local_search_checks = int(self.local_search_checks.get())
            local_search_method = self.local_search_method.get()
            parent_selection = self.parent_selection.get()
            crossover_method = self.crossover_method.get()
            mutation_method = self.mutation_method.get()
            survivor_selection = self.survivor_selection.get()
            if not 0.0 <= crossover_rate <= 1.0:
                raise ValueError("Crossover must be between 0 and 1.")
            if not 0.0 <= mutation_rate <= 1.0:
                raise ValueError("Mutation must be between 0 and 1.")
            if tournament_size < 1:
                raise ValueError("Tournament size must be positive.")
            if local_search_checks < 0:
                raise ValueError("Local search checks cannot be negative.")
            if elite_count < 0:
                raise ValueError("Elite count cannot be negative.")
            if survivor_selection == "Elitism" and elite_count < 1:
                raise ValueError("Elitism requires at least one elite.")
            if not 1 <= customers <= MAX_CUSTOMERS:
                raise ValueError(
                    f"Customers must be between 1 and {MAX_CUSTOMERS}."
                )
            if not 0 <= stations <= len(SAMPLE_PROBLEM.stations):
                raise ValueError(
                    f"Charging stations must be between 0 and {len(SAMPLE_PROBLEM.stations)}."
                )
            config = GeneticConfig(
                population_size=population,
                generations=generations,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                elite_count=elite_count,
                tournament_size=tournament_size,
                local_search_checks=local_search_checks,
                parent_selection=parent_selection,
                crossover_method=crossover_method,
                mutation_method=mutation_method,
                survivor_selection=survivor_selection,
                local_search_method=local_search_method,
            )
            random_mode = self.random_vehicles.get()
            if random_mode not in ("On", "Off"):
                raise ValueError("Random must be On or Off.")
            problem = make_sample_problem(
                customers,
                stations,
                vehicles,
                randomize_vehicles=random_mode == "On",
            )
            selected = self.algorithm.get()
        except (TypeError, ValueError) as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self._stop_route_animation()
        self._performance_baseline = None
        self._performance_histories = {}
        self._performance_progress = None
        self.draw_performance_chart()
        self.run_button.state(("disabled",))
        self.status.set("Running routing algorithms...")

        worker = threading.Thread(
            target=self.run_algorithms,
            args=(config, seed, problem, selected),
            daemon=True,
        )
        worker.start()

    def run_algorithms(
        self,
        config: GeneticConfig,
        seed: int,
        problem: RoutingProblem,
        selected: str,
    ) -> None:
        try:
            solvers: list[tuple[str, Callable[[], Solution]]] = []
            histories: dict[str, dict[int, float]] = {}

            def record_progress(name: str) -> Callable[[int, float], None]:
                histories[name] = {}

                def record(generation: int, objective: float) -> None:
                    histories[name][generation] = objective

                return record

            if selected in ("Greedy", "Genetic", "Memetic", "Compare all"):
                solvers.append(("Greedy baseline", lambda: greedy_solution(problem)))
            if selected in ("Genetic", "Compare all"):
                solvers.append(
                    (
                        "Genetic algorithm",
                        lambda: genetic_search(
                            problem,
                            config,
                            seed,
                            progress_callback=record_progress("Genetic algorithm"),
                        ),
                    )
                )
            if selected in ("Memetic", "Compare all"):
                solvers.append(
                    (
                        "Memetic algorithm",
                        lambda: memetic_search(
                            problem,
                            config,
                            seed,
                            progress_callback=record_progress("Memetic algorithm"),
                        ),
                    )
                )

            output: list[str] = []
            results: list[tuple[str, RouteMetrics]] = []
            for name, solve in solvers:
                started = perf_counter()
                solution = solve()
                runtime = perf_counter() - started
                metrics = fitness_function(problem, solution)
                results.append((name, metrics))
                output.append(self.format_result(name, metrics, runtime, problem))

            result_by_name = dict(results)
            for challenger in ("Genetic algorithm", "Memetic algorithm"):
                if challenger not in result_by_name:
                    continue
                pair = [
                    ("Greedy baseline", result_by_name["Greedy baseline"]),
                    (challenger, result_by_name[challenger]),
                ]
                feasible_pair = [item for item in pair if item[1].feasible]
                winner_name, winner_metrics = min(
                    feasible_pair or pair,
                    key=lambda item: item[1].objective,
                )
                output.append(
                    f"Comparison: Greedy vs {challenger} -> "
                    f"{winner_name} wins (objective={winner_metrics.objective:.2f})"
                )
                if not feasible_pair:
                    output.append("  Neither result is feasible; winner has the lower penalty.")

            feasible_results = [item for item in results if item[1].feasible]
            best_name, best_metrics = min(
                feasible_results or results,
                key=lambda item: item[1].objective,
            )
            output.append(
                f"Best result: {best_name} (objective={best_metrics.objective:.2f})"
            )
            if not feasible_results:
                output.append("No feasible result; showing the lowest-penalty solution.")
            self.root.after(
                0,
                lambda: self.finish_run(
                    output,
                    problem,
                    results,
                    histories,
                ),
            )
        except Exception as exc:
            self.root.after(0, lambda error=exc: self.finish_error(error))

    def format_result(
        self,
        name: str,
        metrics: RouteMetrics,
        runtime_seconds: float,
        problem: RoutingProblem,
    ) -> str:
        route_sections: list[str] = []
        for index, route in enumerate(metrics.routes, start=1):
            section = (
                f"  Vehicle {index} - Color: {problem.vehicles[index - 1].color_name}\n"
                f"   - Battery Capacity: {problem.vehicles[index - 1].battery_capacity_kwh:.1f} kWh\n"
                f"   - payload Capacity: {problem.vehicles[index - 1].payload_capacity_kg:.0f} kg\n"
                f"   - Speed: {problem.vehicles[index - 1].average_speed_kmh:.1f} km/h\n"
                f"   - Consumption: {problem.vehicles[index - 1].consumption_kwh_per_km:.2f} kWh/km + {problem.vehicles[index - 1].load_consumption_factor:.0%} at full load\n"
                f"   - finish at: {metrics.route_completion_times_min[index - 1]:.1f} min\n"
                f"    {' ⟶ '.join(route)}\n"
            )
            if index - 1 < len(metrics.route_timeline):
                for visit in metrics.route_timeline[index - 1]:
                    section += (
                        f"    - {visit.location_id}: arrive {visit.arrival_time_min:.1f} min"
                        f", depart {visit.departure_time_min:.1f} min"
                        f", drive {visit.driving_time_min:.1f} min"
                        f", charge {visit.charging_time_min:.1f} min"
                        f", wait {visit.waiting_time_min:.1f} min"
                        f", service {visit.service_time_min:.1f} min"
                        f", battery {visit.battery_kwh:.2f} kWh"
                        f", payload left {visit.remaining_payload_kg:.1f} kg\n"
                    )
            route_sections.append(section)
        route_text = "\n".join(route_sections)
        return (
            f"{name}\n"
            f"{route_text}\n"
            f"  Feasible: {'Yes' if metrics.feasible else 'No'}\n"
            f"  (violations={metrics.violations}, lateness={metrics.lateness_min:.1f} min)\n"
            f"  Distance: {metrics.distance_km:.2f} km\n"
            f"  Drive: {metrics.driving_time_min:.1f} min\n"
            f"  Charge: {metrics.charging_time_min:.1f} min"
            f"  ({metrics.charging_stops} stops)\n"
            f"  Energy: {metrics.energy_used_kwh:.2f} kWh\n"
            f"  Objective: {metrics.objective:.2f}\n"
            f"  Runtime: {runtime_seconds:.4f} s\n"
        )

    def show_results_context_menu(self, event: tk.Event) -> str:
        if not self.results.tag_ranges("sel"):
            return "break"
        try:
            self.results_context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.results_context_menu.grab_release()
        return "break"

    def copy_selected_results(self) -> None:
        if not self.results.tag_ranges("sel"):
            return
        selected_text = self.results.get("sel.first", "sel.last")
        self.root.clipboard_clear()
        self.root.clipboard_append(selected_text)
        self.status.set("Selected text copied")

    def copy_all_results(self) -> None:
        all_results = self.results.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(all_results)
        self.status.set("All results copied")

    def finish_run(
        self,
        output: list[str],
        problem: RoutingProblem,
        results: list[tuple[str, RouteMetrics]],
        histories: dict[str, dict[int, float]],
    ) -> None:
        self.results.delete("1.0", "end")
        self.results.insert("end", "\n\n".join(output))
        self.current_problem = problem
        self._performance_baseline = next(
            (
                metrics.objective
                for name, metrics in results
                if name == "Greedy baseline"
            ),
            None,
        )
        self._performance_histories = histories
        self._comparison_entries = [
            (name, metrics.routes, metrics.route_completion_times_min)
            for name, metrics in results
        ]
        if self._comparison_entries:
            self.current_routes = self._comparison_entries[0][1]
        self._start_comparison_animation()
        self.run_button.state(("!disabled",))

    def repeat_animations(self) -> None:
        if self._comparison_entries:
            self._start_comparison_animation()

    def _start_comparison_animation(self) -> None:
        self._cancel_animation_callback()
        self._animation_active = False
        self._show_vehicle_markers = True
        self._comparison_animation_started_at = monotonic()
        durations: list[float] = []

        node_lookup = {
            node.id: node
            for node in (
                self.current_problem.depot,
                *self.current_problem.deliveries,
                *self.current_problem.stations,
            )
        }
        for _name, routes, completion_times in self._comparison_entries:
            longest_route_km = max(
                (
                    sum(
                        hypot(
                            node_lookup[end_id].x - node_lookup[start_id].x,
                            node_lookup[end_id].y - node_lookup[start_id].y,
                        )
                        for start_id, end_id in zip(route, route[1:])
                    )
                    for route in routes
                ),
                default=1.0,
            )
            total_seconds = min(10.0, max(4.0, longest_route_km * 0.18))
            durations.append(total_seconds)
        self._comparison_entry_durations = durations
        self._animation_active = True
        self.status.set("Animating route comparisons")
        self._update_performance_progress([0.0] * len(durations))
        self.draw_problem()
        self._schedule_animation()

    def finish_error(self, exc: Exception) -> None:
        self.status.set(f"Failed: {exc}")
        self.run_button.state(("!disabled",))


def main() -> None:
    root = tk.Tk()
    RoutingWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
