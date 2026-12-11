# EV Fleet Routing and Charging

A dependency-free Python example of electric-vehicle delivery routing using a
greedy baseline, a genetic algorithm (GA), and a memetic algorithm (GA plus a
battery-feasible 2-opt or 3-opt local search).

The GUI exposes parent selection, crossover and mutation methods, survivor
selection, elite count, tournament size, local-search checks, and a 2-opt/3-opt
memetic-local-search choice.

## Features

- Fixed city-grid coordinates for a depot, six delivery nodes, and four charging
  stations. Each station has its own charging speed.
- A configurable fleet with per-vehicle battery, payload, speed, consumption,
  and degradation profiles, and separate depot-to-depot routes.
- Delivery time windows, service times, vehicle payload limits, battery capacity,
  load-dependent energy consumption, and distance-based battery degradation.
- Chromosomes explicitly store the delivery permutation, vehicle route split,
  and station visits between deliveries (including each return-to-depot leg).
- A multi-objective score accounts for driving time, energy use, charging time
  and stop count, waiting, lateness, and constraint violations.
- A comparison of the GA and memetic solver against nearest-neighbor greedy
  routing.

Coordinates are kilometres on a Cartesian grid. The model uses straight-line
distance. Energy use rises with the load remaining in each vehicle; charging
fills that vehicle to its degradation-adjusted battery capacity. Queueing and
traffic are not modelled.

Selecting Genetic compares it with Greedy; selecting Memetic compares it with
Greedy. The GUI reports both scores and names the best feasible result (or the
lowest-penalty result if neither is feasible). Compare all runs all three.

## Run

From the project directory:

```powershell
python -m ev_routing
```

Open the desktop GUI:

```powershell
python -m ev_routing --gui
py -m ev_routing --gui
```

The GUI lets you choose 1–50 vehicles/customers and 0–4 charging stations
(vehicles cannot exceed customers). The first six customers and all stations
use the fixed sample data; additional customers are generated deterministically
with sample coordinates, package weights, and broad delivery windows. When a
fleet is generated, every vehicle receives random battery capacity from 25–35
kWh and payload capacity from 100–150 kg. Speed is randomized from 45–60 km/h,
while consumption, load factor, and degradation vary between vehicles. Payload
decreases as deliveries are completed. Each vehicle has a number and a matching
named map color; hexadecimal codes are used only internally for map rendering.
<<<<<<< HEAD
Use Ctrl+mouse wheel to zoom the map around the pointer, including in comparison
mode. Drag with the left mouse button to pan the map. Drag the divider between
the map and results to resize either panel.
Scroll vertically below the map to view the performance chart, which compares
the Greedy baseline with the selected Genetic or Memetic algorithm across
generations. Each curve is revealed live in sync with its matching route
animation. Selecting "Compare all" plots both evolutionary algorithms.
After a route is computed, vehicle markers start together and
=======
Use Ctrl+mouse wheel to zoom the map around the pointer, and drag with the left
mouse button to pan it. Drag the divider between the map and results to resize
either panel. After a route is computed, vehicle markers start together and
>>>>>>> parent of 7a4a73f (ؤبابات)
animate independently; each finishes according to its own route time. Shared
road segments are drawn as subtly separated curves so vehicles' paths remain
distinguishable. Use the button below Results to copy everything, or right-click
selected text there to copy only the selection.

Optional controls:

```powershell
python -m ev_routing --population 64 --generations 150 --seed 11
```

The comparison reports each vehicle's route, feasibility, a weighted objective,
and runtime.
<<<<<<< HEAD

The algorithm implementations are organized in `ev_routing/Algorithms/`:
`greedy.py`, `genetic.py`, and `memetic.py`. Shared route evaluation and travel
helpers remain in `ev_routing/solver.py`.

## Submission report and experiment results

The project report is available as plain text in `results/report.txt`. It
documents the problem definition, literature, chromosome and fitness design,
local search, implementation, GUI, experiment results, and analysis. The
separate GA and MA generation plots are `results/ga_performance.svg` and
`results/ma_performance.svg`. Their source data and the comparison and
sensitivity results are preserved in `results/generation_means.csv`,
`results/experiment_runs.csv`, and `results/experiment_summary.csv`.
=======
>>>>>>> parent of 7a4a73f (ؤبابات)

Run the focused tests:

```powershell
python -m unittest discover -s tests -v
```

## Reproduce the experiment artifacts

Run the algorithm comparison and sensitivity experiments with fixed vehicle
specifications:

```powershell
python run_experiments.py --runs 5 --sensitivity-runs 3
```

The command rewrites `results/experiment_runs.csv`,
`results/experiment_summary.csv`, `results/generation_means.csv`,
`results/ga_performance.svg`, and `results/ma_performance.svg`.
