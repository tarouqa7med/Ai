# EV Fleet Routing and Charging

A dependency-free Python example of electric-vehicle delivery routing using a
greedy baseline, a genetic algorithm (GA), and a memetic algorithm (GA plus a
battery-feasible 2-opt local search).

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
```

The GUI lets you choose 1–50 vehicles/customers and 0–4 charging stations
(vehicles cannot exceed customers). The first six customers and all stations
use the fixed sample data; additional customers are generated deterministically
with sample coordinates, package weights, and broad delivery windows. Vehicle
profiles use the same 25–35 kWh battery, 100–150 kg payload, 45–60 km/h speed,
and per-vehicle consumption/load/degradation ranges, but are generated
deterministically from the GUI's fleet inputs. Repeating a run with the same
inputs therefore keeps the environment and vehicle specifications fixed.
Greedy is deterministic; each GUI Genetic or Memetic run mixes the Seed control
with fresh entropy so the evolutionary search remains stochastic. The GUI
shows best objective progress by generation, with Greedy as a reference.
Payload decreases as deliveries are completed. Each vehicle has a number and a
matching named map color; hexadecimal codes are used only internally for map
rendering.
Use Ctrl+mouse wheel to zoom the map around the pointer, and drag with the left
mouse button to pan it. Drag the divider between the map and results to resize
either panel. After a route is computed, vehicle markers start together and
animate independently; each finishes according to its own route time. Shared
road segments are drawn as subtly separated curves so vehicles' paths remain
distinguishable. Use the button below Results to copy everything, or right-click
selected text there to copy only the selection.

Optional controls:

```powershell
python -m ev_routing --population 64 --generations 150 --crossover 0.8 --mutation 0.25 --seed 11
```

The comparison reports each vehicle's route, feasibility, a weighted objective,
and runtime for the evolutionary algorithms. The Greedy runtime is labelled as
variable rather than printed as a changing number, keeping its result text
identical across repeated runs.

Run the focused tests:

```powershell
python -m unittest discover -s tests -v
```
