"""Tkinter interface for the EV routing example."""

from __future__ import annotations

import random
import threading
import tkinter as tk
from dataclasses import replace
from queue import Empty, Queue
from tkinter import messagebox, ttk
from collections import defaultdict
from math import hypot
from time import monotonic, perf_counter
from typing import Callable

from .models import RouteMetrics, RoutingProblem, Solution
from .sample_data import MAX_CUSTOMERS, SAMPLE_PROBLEM, make_sample_problem
from .solver import (
    GeneticConfig,
    evaluate_solution,
    genetic_search,
    greedy_solution,
    memetic_search,
)


def _fixed_gui_problem(
    customer_count: int,
    station_count: int,
    fleet_size: int,
) -> RoutingProblem:
    problem = make_sample_problem(customer_count, station_count, fleet_size)
    seed = (
        customer_count * (MAX_CUSTOMERS + 1) + station_count
    ) * (MAX_CUSTOMERS + 1) + fleet_size
    rng = random.Random(seed)
    vehicles = tuple(
        replace(
            vehicle,
            battery_capacity_kwh=round(rng.uniform(25.0, 35.0), 1),
            payload_capacity_kg=round(rng.uniform(100.0, 150.0), 1),
            consumption_kwh_per_km=round(rng.uniform(0.20, 0.70), 2),
            average_speed_kmh=round(rng.uniform(45.0, 60.0), 1),
            degradation_per_km=round(rng.uniform(0.00005, 0.00030), 6),
            load_consumption_factor=round(rng.uniform(0.10, 0.60), 2),
        )
        for vehicle in problem.vehicles
    )
    return replace(problem, vehicle=vehicles[0], vehicles=vehicles)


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


class RoutingWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("EV Fleet Routing")
        self.root.geometry("1050x880")
        self.root.minsize(900, 780)

        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        main_panel = ttk.Frame(root)
        main_panel.pack(fill="both", expand=True)
        self.main_canvas = tk.Canvas(main_panel, highlightthickness=0)
        self.main_scrollbar = ttk.Scrollbar(
            main_panel,
            orient="vertical",
            command=self.main_canvas.yview,
        )
        self.main_canvas.configure(yscrollcommand=self.main_scrollbar.set)
        self.main_canvas.pack(side="left", fill="both", expand=True)
        self.main_scrollbar.pack(side="right", fill="y")
        outer = ttk.Frame(self.main_canvas, padding=12)
        self._main_canvas_window = self.main_canvas.create_window(
            (0, 0),
            window=outer,
            anchor="nw",
        )
        outer.bind("<Configure>", self._update_main_scrollregion)
        self.main_canvas.bind("<Configure>", self._resize_main_content)
        self.root.bind_all("<MouseWheel>", self._scroll_main)
        self.root.bind_all("<Button-4>", self._scroll_main)
        self.root.bind_all("<Button-5>", self._scroll_main)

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
        self.crossover_rate = tk.DoubleVar(value=0.8)
        ttk.Spinbox(
            controls,
            from_=0.0,
            to=1.0,
            increment=0.05,
            textvariable=self.crossover_rate,
            width=8,
        ).grid(row=1, column=1, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Mutation").grid(row=1, column=2, padx=(0, 6), pady=4)
        self.mutation_rate = tk.DoubleVar(value=0.25)
        ttk.Spinbox(
            controls,
            from_=0.0,
            to=1.0,
            increment=0.05,
            textvariable=self.mutation_rate,
            width=8,
        ).grid(row=1, column=3, padx=(0, 16), pady=4)

        ttk.Label(controls, text="Vehicles").grid(row=1, column=4, padx=(0, 6), pady=4)
        self.vehicles = tk.IntVar(value=min(2, SAMPLE_PROBLEM.fleet_size))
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

        self.run_button = ttk.Button(
            controls, text="Run routing", command=self.start_run
        )
        self.run_button.grid(row=1, column=8, padx=(16, 0), pady=4)

        content = ttk.Panedwindow(outer, orient="horizontal")
        content.pack(fill="both", expand=True, pady=(10, 0))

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
        result_text_frame = ttk.Frame(results_panel)
        result_text_frame.pack(fill="both", expand=True)
        self.results = tk.Text(
            result_text_frame,
            width=44,
            height=30,
            wrap="word",
            font=("Consolas", 10),
            padx=10,
            pady=8,
            state="disabled",
        )
        self.results.pack(side="left", fill="both", expand=True)
        self.results_scrollbar = ttk.Scrollbar(
            result_text_frame,
            orient="vertical",
            command=self.results.yview,
        )
        self.results_scrollbar.pack(side="right", fill="y")
        self.results.configure(yscrollcommand=self.results_scrollbar.set)
        self.results.bind("<MouseWheel>", self._scroll_results)
        self.results.bind("<Button-4>", self._scroll_results)
        self.results.bind("<Button-5>", self._scroll_results)
        self.results_scrollbar.bind("<MouseWheel>", self._scroll_results)
        self.results_scrollbar.bind("<Button-4>", self._scroll_results)
        self.results_scrollbar.bind("<Button-5>", self._scroll_results)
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

        objective_panel = ttk.LabelFrame(
            outer,
            text="Fitness / Objective convergence",
            padding=8,
        )
        objective_panel.pack(fill="x", pady=(10, 0))
        self.objective_status = tk.StringVar(
            value="Progress: 0% | Best Objective: --"
        )
        ttk.Label(
            objective_panel,
            textvariable=self.objective_status,
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        self.objective_canvas = tk.Canvas(
            objective_panel,
            height=200,
            bg="white",
            highlightthickness=1,
            highlightbackground="#ccd4df",
        )
        self.objective_canvas.pack(fill="x", expand=True)
        self._objective_history: dict[str, list[tuple[int, float]]] = {}
        self._objective_generation_totals: dict[str, int] = {}
        self._objective_visible: dict[str, tuple[float, float]] = {}
        self._objective_tweens: dict[
            str, tuple[float, float, float, float, float, float]
        ] = {}
        self._greedy_objective: float | None = None
        self._objective_updates: Queue[tuple[str, int, int, float]] = Queue()
        self._objective_poll_id: str | None = None
        self._objective_animation_id: str | None = None
        self._objective_active_name: str | None = None
        self._objective_completion: tuple[str, int, float] | None = None
        self._run_active = False
        self.objective_canvas.bind(
            "<Configure>",
            self._resize_objective_chart,
        )
        self._draw_objective_chart()
        self.root.after_idle(self._draw_objective_chart)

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

    def _draw_comparison_maps(
        self,
        canvas: tk.Canvas,
        problem: RoutingProblem,
        progress: list[float] | None,
    ) -> None:
        slot_width = 520
        height = max(canvas.winfo_height(), 420)
        canvas.configure(scrollregion=(0, 0, slot_width * len(self._comparison_entries), height))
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
                left + 20,
                18,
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
                x = left + pad + ((node.x - min_x) / span_x) * (width - 2 * pad)
                y = pad + ((max_y - node.y) / span_y) * (height - 2 * pad)
                return self._transform_map_point(x, y)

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

    def _scroll_results(self, event: tk.Event) -> str:
        if getattr(event, "num", None) == 4:
            units = -1
        elif getattr(event, "num", None) == 5:
            units = 1
        elif event.delta:
            units = int(-event.delta / 120)
            if units == 0:
                units = -1 if event.delta > 0 else 1
        else:
            return "break"
        self.results.yview_scroll(units, "units")
        return "break"

    def _resize_main_content(self, event: tk.Event) -> None:
        self.main_canvas.itemconfigure(self._main_canvas_window, width=event.width)

    def _update_main_scrollregion(self, event: tk.Event) -> None:
        bounds = self.main_canvas.bbox("all")
        if bounds is not None:
            self.main_canvas.configure(
                scrollregion=(
                    bounds[0],
                    bounds[1],
                    bounds[2],
                    max(bounds[3], event.height),
                )
            )

    def _scroll_main(self, event: tk.Event) -> str:
        if getattr(event, "num", None) == 4:
            units = -1
        elif getattr(event, "num", None) == 5:
            units = 1
        elif event.delta:
            units = int(-event.delta / 120)
            if units == 0:
                units = -1 if event.delta > 0 else 1
        else:
            return "break"
        self.main_canvas.yview_scroll(units, "units")
        return "break"

    def _resize_objective_chart(self, event: tk.Event) -> None:
        if event.width > 1:
            self._draw_objective_chart()

    def _draw_objective_chart(self) -> None:
        canvas = self.objective_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 500)
        height = max(canvas.winfo_height(), 170)
        left, right = 72, width - 24
        top, bottom = 22, height - 45
        history_values = [
            objective
            for history in self._objective_history.values()
            for _, objective in history
        ]
        objectives = history_values[:]
        if self._greedy_objective is not None:
            objectives.append(self._greedy_objective)
        scale_max = max(max(objectives, default=0.0) * 1.1, 1.0)

        canvas.create_text(
            20,
            (top + bottom) / 2,
            text="Objective",
            angle=90,
            font=("Segoe UI", 9, "bold"),
        )
        canvas.create_line(left, top, left, bottom, fill="#52616b")
        canvas.create_line(left, bottom, right, bottom, fill="#52616b")

        for tick in range(5):
            fraction = tick / 4
            y = bottom - fraction * (bottom - top)
            canvas.create_line(left, y, right, y, fill="#e5e9ef")
            canvas.create_text(
                left - 8,
                y,
                text=f"{scale_max * fraction:.0f}",
                anchor="e",
                font=("Segoe UI", 8),
            )
            x = left + fraction * (right - left)
            canvas.create_text(
                x,
                bottom + 11,
                text=f"{fraction:.0%}",
                anchor="n",
                font=("Segoe UI", 8),
            )
        canvas.create_text(
            (left + right) / 2,
            height - 4,
            text="Generation progress",
            anchor="s",
            font=("Segoe UI", 9),
        )

        if not objectives:
            canvas.create_text(
                (left + right) / 2,
                (top + bottom) / 2,
                text="Run GA or MA to track objective by generation.",
                fill="#667085",
            )
        if self._greedy_objective is not None:
            y = bottom - self._greedy_objective / scale_max * (bottom - top)
            canvas.create_line(
                left,
                y,
                right,
                y,
                fill="#667085",
                dash=(5, 3),
                width=2,
            )
            canvas.create_text(
                right - 4,
                y - 8,
                text=f"Greedy: {self._greedy_objective:.2f}",
                anchor="e",
                fill="#475467",
                font=("Segoe UI", 8),
            )

        colors = {
            "Genetic algorithm": "#2f80ed",
            "Memetic algorithm": "#e67e22",
        }
        visual_offsets = {
            "Genetic algorithm": -4.0,
            "Memetic algorithm": 4.0,
        }
        for name, history in self._objective_history.items():
            visible_generation, visible_objective = self._objective_visible.get(
                name,
                (float(history[0][0]), history[0][1]),
            )
            total_generations = max(
                self._objective_generation_totals.get(name, 1),
                1,
            )
            points = [
                (
                    left + generation / total_generations * (right - left),
                    bottom - objective / scale_max * (bottom - top),
                )
                for generation, objective in history
                if generation < visible_generation
            ]
            points.append(
                (
                    left
                    + visible_generation
                    / total_generations
                    * (right - left),
                    bottom
                    - visible_objective
                    / scale_max
                    * (bottom - top),
                )
            )
            # Render-only offsets keep overlapping algorithm curves distinct.
            vertical_offset = visual_offsets.get(name, 0.0)
            points = [
                (
                    x,
                    min(bottom, max(top, y + vertical_offset)),
                )
                for x, y in points
            ]
            color = colors.get(name, "#27ae60")
            if len(points) > 1:
                canvas.create_line(
                    *(coordinate for point in points for coordinate in point),
                    fill=color,
                    width=2,
                    smooth=True,
                    splinesteps=12,
                )
            for x, y in points:
                canvas.create_oval(
                    x - 3,
                    y - 3,
                    x + 3,
                    y + 3,
                    fill=color,
                    outline="white",
                )
            if points:
                canvas.create_text(
                    points[-1][0] - 4,
                    points[-1][1] - 9,
                    text=f"{name}: {visible_objective:.2f}",
                    anchor="e",
                    fill=color,
                    font=("Segoe UI", 8, "bold"),
                )

    def _reset_objective_progress(self) -> None:
        if self._objective_animation_id is not None:
            self.root.after_cancel(self._objective_animation_id)
            self._objective_animation_id = None
        while True:
            try:
                self._objective_updates.get_nowait()
            except Empty:
                break
        self._objective_history.clear()
        self._objective_generation_totals.clear()
        self._objective_visible.clear()
        self._objective_tweens.clear()
        self._greedy_objective = None
        self._objective_active_name = None
        self._objective_completion = None
        self.objective_status.set("Progress: 0% | Best Objective: --")
        self._draw_objective_chart()

    def _schedule_objective_progress_poll(self) -> None:
        if self._objective_poll_id is None:
            self._objective_poll_id = self.root.after(
                40,
                self._poll_objective_progress,
            )

    def _poll_objective_progress(self) -> None:
        self._objective_poll_id = None
        self._drain_objective_progress()
        if self._run_active:
            self._schedule_objective_progress_poll()

    def _objective_value_at(
        self,
        name: str,
        now: float,
    ) -> tuple[float, float]:
        tween = self._objective_tweens.get(name)
        if tween is None:
            return self._objective_visible.get(name, (0.0, 0.0))

        (
            started_at,
            duration,
            start_generation,
            start_objective,
            target_generation,
            target_objective,
        ) = tween
        progress = min(1.0, max(0.0, (now - started_at) / duration))
        current = (
            start_generation + (target_generation - start_generation) * progress,
            self._objective_at_generation(
                name,
                start_generation
                + (target_generation - start_generation) * progress,
                start_objective
                + (target_objective - start_objective) * progress,
            ),
        )
        self._objective_visible[name] = current
        if progress >= 1.0:
            self._objective_visible[name] = (
                target_generation,
                target_objective,
            )
            del self._objective_tweens[name]
        return self._objective_visible[name]

    def _objective_at_generation(
        self,
        name: str,
        generation: float,
        fallback: float,
    ) -> float:
        history = self._objective_history.get(name, [])
        if not history:
            return fallback
        if generation <= history[0][0]:
            return history[0][1]
        for (start, start_value), (end, end_value) in zip(
            history,
            history[1:],
        ):
            if generation <= end:
                progress = (generation - start) / max(end - start, 1)
                return start_value + (end_value - start_value) * progress
        return history[-1][1]

    def _set_objective_target(
        self,
        name: str,
        generation: int,
        total: int,
        objective: float,
    ) -> None:
        self._objective_generation_totals[name] = total
        target = (float(generation), objective)
        now = monotonic()
        if name not in self._objective_visible:
            self._objective_visible[name] = target
            self._objective_active_name = name
            return

        start_generation, start_objective = self._objective_value_at(name, now)
        existing = self._objective_tweens.get(name)
        if (
            existing is not None
            and existing[4] == target[0]
            and existing[5] == target[1]
        ):
            self._objective_active_name = name
            return
        if (start_generation, start_objective) == target:
            self._objective_active_name = name
            return

        duration = min(
            0.22,
            max(0.07, abs(target[0] - start_generation) * 0.025),
        )
        self._objective_tweens[name] = (
            now,
            duration,
            start_generation,
            start_objective,
            target[0],
            target[1],
        )
        self._objective_active_name = name
        self._schedule_objective_animation()

    def _schedule_objective_animation(self) -> None:
        if self._objective_animation_id is None:
            self._objective_animation_id = self.root.after(
                16,
                self._animate_objective_progress,
            )

    def _animate_objective_progress(self) -> None:
        self._objective_animation_id = None
        now = monotonic()
        for name in tuple(self._objective_tweens):
            self._objective_value_at(name, now)

        active_name = self._objective_active_name
        if active_name in self._objective_visible:
            generation, objective = self._objective_visible[active_name]
            total = max(self._objective_generation_totals.get(active_name, 1), 1)
            percentage = min(100.0, max(0.0, 100.0 * generation / total))
            self.objective_status.set(
                f"{active_name}: {percentage:.1f}% "
                f"(generation {generation:.1f}/{total}) | "
                f"Best Objective: {objective:.2f}"
            )

        self._draw_objective_chart()
        if self._objective_tweens:
            self._schedule_objective_animation()
        elif self._objective_completion is not None:
            name, generations, objective = self._objective_completion
            self.objective_status.set(
                f"{name}: 100% (generation {generations}/{generations}) | "
                f"Best Objective: {objective:.2f}"
            )
            self._objective_completion = None

    def _drain_objective_progress(self) -> None:
        changed = False
        while True:
            try:
                name, generation, total, objective = (
                    self._objective_updates.get_nowait()
                )
            except Empty:
                break

            changed = True
            if name == "Greedy baseline":
                self._greedy_objective = objective
                continue

            self._objective_generation_totals[name] = total
            history = self._objective_history.setdefault(name, [])
            point = (generation, objective)
            if history and history[-1][0] == generation:
                history[-1] = point
            else:
                history.append(point)
            self._set_objective_target(name, generation, total, objective)

        if changed:
            self._draw_objective_chart()

    def _transform_map_point(self, x: float, y: float) -> tuple[float, float]:
        return (
            x * self.map_zoom + self.map_offset_x,
            y * self.map_zoom + self.map_offset_y,
        )

    def draw_problem(self) -> None:
        canvas = self.map_canvas
        progress = self._current_animation_progress() if self._show_vehicle_markers else None
        self._cancel_animation_callback()
        self._vehicle_items = []
        canvas.delete("all")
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
            self._draw_comparison_maps(canvas, problem, progress)
            return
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
            )
            y = (
                pad + ((max_y - node.y) / span_y) * (height - 2 * pad)
            )
            return self._transform_map_point(x, y)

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

    def zoom_map(self, event: tk.Event) -> str:
        if event.delta:
            zoom_factor = 1.1 ** (event.delta / 120)
        else:
            zoom_factor = 1.1 if event.num == 4 else 1 / 1.1

        new_zoom = min(8.0, max(0.25, self.map_zoom * zoom_factor))
        zoom_factor = new_zoom / self.map_zoom
        pointer_x = self.map_canvas.canvasx(event.x)
        pointer_y = self.map_canvas.canvasy(event.y)
        self.map_offset_x = pointer_x - (pointer_x - self.map_offset_x) * zoom_factor
        self.map_offset_y = pointer_y - (pointer_y - self.map_offset_y) * zoom_factor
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
            if not 0.0 <= crossover_rate <= 1.0:
                raise ValueError("Crossover must be between 0 and 1.")
            if not 0.0 <= mutation_rate <= 1.0:
                raise ValueError("Mutation must be between 0 and 1.")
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
            )
            problem = _fixed_gui_problem(customers, stations, vehicles)
            selected = self.algorithm.get()
        except (TypeError, ValueError) as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self._stop_route_animation()
        self._reset_objective_progress()
        self._run_active = True
        self._schedule_objective_progress_poll()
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

            def progress_reporter(name: str) -> Callable[[int, float], None]:
                def report(generation: int, objective: float) -> None:
                    self._objective_updates.put(
                        (name, generation, config.generations, objective)
                    )

                return report

            if selected in ("Greedy", "Genetic", "Memetic", "Compare all"):
                solvers.append(("Greedy baseline", lambda: greedy_solution(problem)))
            if selected in ("Genetic", "Compare all"):
                genetic_seed = seed ^ random.SystemRandom().getrandbits(64)
                solvers.append(
                    (
                        "Genetic algorithm",
                        lambda: genetic_search(
                            problem,
                            config,
                            genetic_seed,
                            progress_callback=progress_reporter(
                                "Genetic algorithm"
                            ),
                        ),
                    )
                )
            if selected in ("Memetic", "Compare all"):
                memetic_seed = seed ^ random.SystemRandom().getrandbits(64)
                solvers.append(
                    (
                        "Memetic algorithm",
                        lambda: memetic_search(
                            problem,
                            config,
                            memetic_seed,
                            progress_callback=progress_reporter(
                                "Memetic algorithm"
                            ),
                        ),
                    )
                )

            output: list[str] = [self.format_vehicle_specifications(problem)]
            results: list[tuple[str, RouteMetrics]] = []
            for name, solve in solvers:
                started = perf_counter()
                solution = solve()
                runtime = perf_counter() - started
                metrics = evaluate_solution(problem, solution)
                results.append((name, metrics))
                if name == "Greedy baseline":
                    self._objective_updates.put(
                        (name, 0, 0, metrics.objective)
                    )
                output.append(self.format_result(name, metrics, runtime))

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
                ),
            )
        except Exception as exc:
            self.root.after(0, lambda error=exc: self.finish_error(error))

    def format_result(
        self,
        name: str,
        metrics: RouteMetrics,
        runtime_seconds: float,
    ) -> str:
        runtime = (
            "not included (wall-clock time varies)"
            if name == "Greedy baseline"
            else f"{runtime_seconds:.4f} s"
        )
        route_sections: list[str] = []
        for index, route in enumerate(metrics.routes, start=1):
            section = (
                f"  Vehicle {index}\n"
                f"   - Route: {' ⟶ '.join(route)}\n"
                f"   - Finish at (depot): {metrics.route_completion_times_min[index - 1]:.1f} min\n"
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
            f"  Runtime: {runtime}\n"
        )

    @staticmethod
    def format_vehicle_specifications(problem: RoutingProblem) -> str:
        vehicle_sections = ["Used Vehicles Specifications"]
        for index, vehicle in enumerate(problem.vehicles, start=1):
            vehicle_sections.append(
                f"  Vehicle {index} / ID: {index}\n"
                f"   - Color: {vehicle.color_name}\n"
                f"   - Battery Capacity: {vehicle.battery_capacity_kwh:.1f} kWh\n"
                f"   - Payload: {vehicle.payload_capacity_kg:.0f} kg\n"
                f"   - Speed: {vehicle.average_speed_kmh:.1f} km/h\n"
                f"   - Consumption: {vehicle.consumption_kwh_per_km:.2f} kWh/km"
                f" + {vehicle.load_consumption_factor:.0%} at full load"
            )
        return "\n".join(vehicle_sections)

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
    ) -> None:
        self._drain_objective_progress()
        self._run_active = False
        if self._objective_poll_id is not None:
            self.root.after_cancel(self._objective_poll_id)
            self._objective_poll_id = None
        self.results.configure(state="normal")
        try:
            self.results.delete("1.0", "end")
            self.results.insert("end", "\n\n".join(output))
        finally:
            self.results.configure(state="disabled")
        self.current_problem = problem
        for name, metrics in results:
            if name == "Greedy baseline":
                self._greedy_objective = metrics.objective
                continue
            history = self._objective_history.setdefault(name, [])
            total = self._objective_generation_totals.get(name, 0)
            final_point = (total, metrics.objective)
            if history and history[-1] != final_point:
                if history[-1][0] == total:
                    history[-1] = final_point
                else:
                    history.append(final_point)
                self._set_objective_target(
                    name,
                    total,
                    max(total, 1),
                    metrics.objective,
                )
        self._comparison_entries = [
            (name, metrics.routes, metrics.route_completion_times_min)
            for name, metrics in results
        ]
        if self._comparison_entries:
            self.current_routes = self._comparison_entries[0][1]
        evolutionary_results = [
            item
            for item in results
            if item[0] in ("Genetic algorithm", "Memetic algorithm")
        ]
        if evolutionary_results:
            name, metrics = evolutionary_results[-1]
            generations = self._objective_generation_totals.get(name, 0)
            self._objective_completion = (
                name,
                generations,
                metrics.objective,
            )
            self._objective_active_name = name
            self._schedule_objective_animation()
        elif self._greedy_objective is not None:
            self.objective_status.set(
                f"Greedy baseline: 100% | "
                f"Objective: {self._greedy_objective:.2f}"
            )
        self._draw_objective_chart()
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
        self._objective_tweens.clear()
        evolutionary_names = []
        for entry, duration in zip(
            self._comparison_entries,
            durations,
        ):
            name = entry[0]
            history = self._objective_history.get(name)
            if not history:
                continue
            start_generation, start_objective = history[0]
            target_generation, target_objective = history[-1]
            self._objective_visible[name] = (
                float(start_generation),
                start_objective,
            )
            self._objective_tweens[name] = (
                self._comparison_animation_started_at,
                duration,
                float(start_generation),
                start_objective,
                float(target_generation),
                target_objective,
            )
            evolutionary_names.append(name)
        if evolutionary_names:
            name = evolutionary_names[-1]
            history = self._objective_history[name]
            generations = self._objective_generation_totals.get(
                name,
                history[-1][0],
            )
            self._objective_active_name = name
            self._objective_completion = (
                name,
                generations,
                history[-1][1],
            )
            self._schedule_objective_animation()
        self._animation_active = True
        self.status.set("Animating route comparisons")
        self._draw_objective_chart()
        self.draw_problem()
        self._schedule_animation()

    def finish_error(self, exc: Exception) -> None:
        self._drain_objective_progress()
        self._run_active = False
        if self._objective_poll_id is not None:
            self.root.after_cancel(self._objective_poll_id)
            self._objective_poll_id = None
        self.status.set(f"Failed: {exc}")
        self.run_button.state(("!disabled",))


def main() -> None:
    root = tk.Tk()
    RoutingWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
