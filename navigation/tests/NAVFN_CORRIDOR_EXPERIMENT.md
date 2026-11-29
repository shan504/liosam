# Offline NavFn bend experiment

Run from the checkout with a local copy of the official Navigation2 Humble
source. Nothing in normal startup downloads or compiles this experiment.

```bash
python3 navigation/tests/navfn_corridor_experiment.py \
  --source "$NAV2_SOURCE/nav2_navfn_planner/src/navfn.cpp" \
  --include "$NAV2_SOURCE/nav2_navfn_planner/include"
```

Sources:

- https://github.com/ros-navigation/navigation2/blob/humble/nav2_navfn_planner/src/navfn.cpp
- https://github.com/ros-navigation/navigation2/blob/humble/nav2_navfn_planner/include/nav2_navfn_planner/navfn.hpp
- https://github.com/ros-navigation/navigation2/blob/humble/nav2_navfn_planner/src/navfn_planner.cpp
- https://api.nav2.org/nav2-humble/html/keepout__filter_8cpp_source.html
- https://api.nav2.org/nav2-humble/html/costmap__2d_8cpp_source.html

The runner compiles the supplied, unchanged NavFn core with a logging-only
stub. It matches Humble's A* setting, swapped expansion/extraction endpoints,
path reversal and map-to-world conversion. Three variants receive identical
start/goal cells, original road, 5cm resolution and 5cm physical inflation:
the old binary permission, the newly authorized 1m-expanded permission alone,
and that same expanded permission with the production global preference.
`road_permission_rows` supplies both new permission and costs; the runner
uses Humble's round(occupancy * 254 / 100) conversion. Physical inflation is
computed against each variant's actual hard boundary. Footprint checks use
that same permission, rather than incorrectly testing new paths against the
old boundary.

Two original 1m-wide bends use different radii and origins. The report records
original-core deviation and complete 0.82m by 0.46m footprint overlaps using a centered 25cm
tangent window, excluding 25cm at each endpoint. Those diagnostics demonstrate
the point-planner corner-cutting mechanism and the benefit of centering; they
are not a ROS launch, full dynamic trajectory test or physical robot trial.
Endpoint orientation, moving obstacles, localization errors and DWB's actual
tracking are still checked by the running stack. No safety gate is bypassed.

The separate global preference is raw occupancy 0..10 in the original road
and 10..30 across its 1m shoulder (costmap at most76), below NavFn's inscribed
obstacle threshold253 and DWB's lethal threshold254. Static map and binary
permission agree on the enlarged allowed area. All allowed cells stay free
there, and local obstacle processing receives no preference filter. The
`corridor_core` artifact retains the original road plus existing15cm body
clearance so three-dimensional display does not erase nearby trees merely
because their positions fall inside the new navigation shoulder.

Results with the official Humble source SHA256
`37e985cfed77392ded35e5d04515cfbaadf7f28f70db761315b6768e85111dab`:

| Bend | Variant | Footprint overlap samples | Median distance from original road center | Path samples outside original core |
| --- | --- | ---: | ---: | ---: |
| Radius3m, origin(0,0) | Old binary | 138 | 0.336m | 0 |
| Same | Expanded binary | 0 | 0.623m | 101 |
| Same | Expanded plus preference | 0 | 0.096m | 0 |
| Radius4m, origin(17,-9) | Old binary | 163 | 0.342m | 0 |
| Same | Expanded binary | 0 | 0.802m | 156 |
| Same | Expanded plus preference | 0 | 0.124m | 0 |

On the development CPU, complete final boundary export for3345 by2984 cells
(core, expanded mask, static map, preference, YAML, hashes and observed-free
index), with SciPy imports blocked, took3.648seconds and86.80MiB process peak
RSS. This is an implementation benchmark, not a Go2 runtime guarantee. The
outputs are cached in the final boundary stage; modifying this policy does
not invalidate the expensive PCD/terrain conversion cache.
