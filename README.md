# Electrode Router

A standalone Python tool for placing electrodes on complex planar support structures and routing mutually isolated metal wires to an **existing outer support rim**. It reads GDS geometry, searches for a feasible layout, exports GDS, and independently checks the exported integer-grid geometry.

The package provides a Python API, a command line interface and an interactive notebook. It runs locally without a web service and is released under the [MIT license](LICENSE).

## Install

Use Python **3.11 or newer**, preferably in a dedicated virtual environment. Run these commands from this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[notebook]"
.\.venv\Scripts\python.exe -m jupyterlab notebooks/quickstart.ipynb
```

On Linux/macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. To install the core alone, use `python -m pip install .`. To enable PNG previews without Jupyter, use `python -m pip install ".[preview]"`.

Core dependencies are declared in `pyproject.toml`: NumPy, SciPy/HiGHS, Shapely/GEOS, gdstk, pyclipper, NetworkX and psutil. The ring workflow does not require OpenCV, scikit-image, a browser, or a running web service.

## Start with the notebook

[notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) includes:

1. A small support structure generated at runtime, so no dataset is bundled.
2. An input-path switch for your own GDS.
3. Editable process rules, device center, rim selection and symmetry settings.
4. One layout run, a plot, verified counts, actual stage times and uniformity.
5. Access to routing and three-layer simulation exports, plus a batch template.

The notebook is distributed without saved execution output. It writes new results only when you run it. Each execution uses a new result directory.

## Python API

All physical lengths and coordinates below are in **micrometres (um)**, even if the input GDS uses another user unit. The allowed radius constrains electrode **centers**, not every point of an electrode or wire.

```python
from electrode_router import ProcessRules, RingSettings, SymmetrySettings, run_layout

rules = ProcessRules(
    electrode_diameter_um=30,
    minimum_center_spacing_um=70,
    electrode_region_radius_um=1500,
    wire_width_um=4,
    spacing_um=3,
    margin_um=2,
)
search = RingSettings(
    optimization_time_limit_s=30,
    device_center_um=(0, 0),  # Set this in the input GDS coordinate system.
    target_mode="auto",
    prefer_center=False,
)
result = run_layout(
    "path/to/your_structure.gds",
    "results/my_first_run",  # Must not exist yet.
    rules=rules,
    search=search,
    symmetry=SymmetrySettings(enabled=False),
    support_layer=(10, 0),
    previews=True,           # Optional matplotlib dependency.
    save_navigation=False,   # Avoid large intermediate graph/region files.
    simulation=True,         # Default: audited three-layer export.
)
print(result.electrode_count)
print(result.routing_gds)
print(result.simulation_gds)
print(result.summary["routing"]["timings"])
```

`run_layout` creates a new directory and refuses to reuse one that exists. Input files are never modified. An exception leaves `failure.json` and any available diagnostics in that new directory; it is not a completed result.

Default values in `ProcessRules()` are:

| Setting | Default |
| --- | ---: |
| Electrode diameter | 30 um |
| Minimum center spacing | 70 um |
| Allowed electrode-center radius | 1500 um |
| Wire width | 5 um |
| Inter-network metal spacing | 4 um |
| Metal-to-support boundary margin | 4 um |
| Preferred rim detection depth (`collector_clearance_um`) | 25 um |

The example above explicitly uses 4/3/2 um wire/gap/margin instead. Changing these rules changes the geometric problem; inspect the saved rules when comparing runs.

## Device center and target rim

Without an explicit center, the tool uses the center of the support's minimum enclosing circle, rounded to the native GDS grid. Set `device_center_um` when the geometric center differs from your device reference. The same effective center controls the placement disk, symmetry and centrality preference.

`RingSettings.target_mode` accepts:

| Mode | Settings | Meaning |
| --- | --- | --- |
| `auto` | None | Detect an enclosing supported outer rim from the input. |
| `circle` | `target_center_um`, `target_radius_um`, `target_width_um` | Use a band around the requested circular outline to select existing support. |
| `polygon` | `target_polygon_um=[[x,y], ...]`, `target_width_um` | Use a band around a simple closed polygon outline. |
| `layer` | `target_layer=(layer, datatype)` | Use a GDS marker region identifying an existing rim. |

Circle and polygon modes are **selection masks**, not commands to add a new ring. A target must yield one supported closed annulus enclosing the device center after wire-clearance erosion. It may be circular, rectangular, wavy or nonconvex. A broken, too narrow, ambiguous, or absent rim raises a diagnostic error. A target marker layer is not automatically merged into the input support used for routing.

## Symmetry, center preference and uniformity

```python
symmetry = SymmetrySettings(
    enabled=True,
    mode="c4",            # auto, c2, c3, c4, c6, c8, or mirror
    axis_angle_deg=0,      # Reflection axis, when mode="mirror".
    tolerance_um=None,    # Default: twice the native GDS grid spacing.
)
```

Symmetry is a **hard electrode-position constraint applied before routing**. Only complete position orbits may be selected; an unroutable member removes its whole orbit. Exported electrode centers are checked independently. The wires themselves need not have symmetric shapes. Symmetry can reduce the achievable electrode count. `auto` ranks support symmetries as a geometric heuristic; it does not search all possible symmetry choices for the best count.

`RingSettings(prefer_center=True)` enables a second optimization phase: minimize the sum of squared electrode radii at the retained electrode count. It has priority below count and feasibility. It does not force every electrode into the center, and a budget-limited secondary phase need not reach its optimum.

`summary["routing"]["electrode_uniformity"]` reports an area-weighted coverage score on the **whole declared disk**, including unsupported empty areas:

`U = R^2 / (2 N E_disk[distance_to_nearest_electrode_center^2])`.

Higher is better; a score of 1 is an ideal geometric bound, not generally an attainable tiling. The report includes a numerical bracket. With fewer than two electrodes, the score is undefined. Uniformity is a diagnostic metric, not a placement objective. For additional nearest-neighbor and coverage statistics, call `evaluate_distribution(...)` with the audited centers.

## Command line

After installation, `electrode-router` and `python -m electrode_router` expose the same commands:

```powershell
python -m electrode_router route "C:\inputs\layout.gds" --output "results\run_01" --radius 1500 --electrode-diameter 30 --center-spacing 70 --wire-width 4 --gap 3 --margin 2 --device-center 0 0 --previews
python -m electrode_router route --help
```

Omit `--output` to create a uniquely named directory under `results/`. Add `--symmetry c4` or `--prefer-center` when desired. `--target-mode layer --target-layer 50 0` selects a tagged target. `--target-polygon outline.json` reads polygon vertices from a JSON file and requires `--target-mode polygon`.

`--optimization-seconds 30` limits the finite MILP search, **not the entire workflow**. In the CLI, `0` means unlimited; in the Python API use `None`. Candidate generation, conflict construction, topology filtering, export, readback and audits have their own actual elapsed times. Progress fractions are stage markers and must not be interpreted as an ETA.

## Output files

| File | Purpose |
| --- | --- |
| `summary.json` | Rules, search settings, verified count, finite-model statistics, bounds, symmetry, uniformity, actual timings and file list. |
| `routing.gds` | Original hierarchy plus electrode islands, independent metal networks and audit markers. |
| `routing.width_witness.json` | Native-grid centerline witness bound to input/output SHA-256 hashes. |
| `integer_polygon_audit.json` | Independent exported connectivity, width, spacing, support provenance, center and symmetry checks. |
| `navigation_diagnostics.json` | Topology/construction diagnostics, including failure details when available. |
| `<original_stem>_pre_simulation.gds` | Three material masks, generated for a nonempty audited layout by default. |
| `simulation_export.json` | Native-grid material-set/readback checks and actual postprocessing times. |
| `symmetry_layout.json` | Present when symmetry is enabled. |
| `graph.png`, `routing.png` | Present with `previews=True` / `--previews`. |
| `graph.json.gz`, `regions.json.gz` | Potentially large artifacts, saved only with `save_navigation=True` / `--save-navigation`. |

`routing.timings.total_seconds` excludes the subsequent simulation export; `actual_total_seconds` includes it. A zero-electrode audited result is valid as a constructive count of zero, but has no simulation file because there is no Au or electrode-opening mask. It does not prove physical infeasibility.

Routing GDS layer numbers are allocated around existing input layers. Always read `routing.gds_roundtrip_audit.output_layers` instead of assuming a fixed mapping. Preferred generated layers are 20 (metal), 30 (electrode openings), 31 (rim contacts), 33 (island provenance) and 35 (target rim). Metal and marker datatypes identify independent networks. Local electrode support islands are added to the selected support specification and preserve the audited support topology. Existing unrelated input layers remain in `routing.gds`.

The simulation GDS always contains exactly:

| Specification | Material mask |
| --- | --- |
| **10/0** | Bottom SU8: support (including electrode islands) union target-rim marker. |
| **20/0** | Au: union of all electrode and wire metal networks. |
| **30/0** | Top SU8: bottom SU8 minus electrode-opening markers. |

The original 35/0 target marker, or its allocated replacement, belongs to SU8. Simulation datatypes are flattened to 0. These are **2D masks**; assign layer thicknesses and vertical positions in your simulator.

To postprocess a saved audited run without rerouting:

```powershell
python -m electrode_router simulation "results\run_01" --output "results\another_copy_pre_simulation.gds"
```

`export_simulation_from_run(run_dir, destination)` offers the same operation in Python and verifies the routing hash before use. Existing destination files are refused. The lower-level `export_simulation_gds(source, destination, layers)` accepts an explicit layer mapping; it checks mask conversion, not the source layout's routing feasibility.

## Algorithm and scope

1. Flatten the selected support geometry and establish the native GDS grid.
2. Erode support by wire radius plus margin, detect/select the existing rim, and build a topology-checked constrained triangulation and navigation dual.
3. Compress corridors, sample source positions and generate complete symmetry orbits when requested. Original vector geometry remains authoritative.
4. Build a finite library of supported paths, offset lanes, electrodes and local support islands. Geometry checks reject unsupported alternatives.
5. Build spatially indexed metal, island and center-spacing conflicts; compress compatible conflict rows; solve the binary selection problem with HiGHS.
6. Check joint support topology, export GDS, independently read it back on its integer grid, then optionally export and audit simulation masks.

The implementation is geometry-based and does not dispatch on a filename or known structure family. It is **not guaranteed to solve every arbitrary GDS**. It requires suitable planar support, resolvable polygons and an enclosing rim that survives the requested clearance. Numerical degeneracies or unsupported topology may be rejected with diagnostics. Local support additions must also be acceptable for your fabrication process.

The verified count is a **constructive lower bound**. MILP optimality, when reported, concerns only the generated finite candidate/route library. It is not a proof that movable electrodes and all continuous routes were exhausted. The analytic center-packing upper bound ignores routing and may be loose. An audit pass establishes the listed exported rules, not universal fabrication DRC or device performance. Small or empty finite searches do not establish continuous impossibility.

Complexity is data-dependent: spatial indexes and corridor compression reduce typical work, but densely interacting route libraries can still have quadratic conflict counts, and binary selection has exponential worst-case complexity. Reduce `routes_per_candidate` or increase `candidate_step_um` for a smaller search, with an explicit possible loss of solution quality. Tightening fabrication tolerances to gain speed changes the problem and is not advised.

`GDS_GEOMETRY_THREADS=2` can limit geometry worker threads when sharing a machine. `GDS_GEOMETRY_CACHE_MB=0` disables the bounded in-memory mesh cache; the default is 512 MiB. No disk cache is used. Thread-local GEOS objects avoid sharing mutable prepared-polygon indexes between worker threads. Do not run multiple public layout calls concurrently in one Python process; separate processes are preferable for parallel batches, each with a unique output path.

## Source map and verification

```text
electrode-router/
  pyproject.toml
  README.md
  LICENSE
  notebooks/quickstart.ipynb
  src/electrode_router/
    api.py, cli.py             Public Python and command line interfaces
    rules.py, ring_router.py  Process/search settings and ring workflow
    geometry_io.py            Vector GDS support loading
    island_router.py          Navigation, route columns and selection solver
    certified_mesh.py         Constrained mesh and topology certificates
    symmetry.py, ring_symmetry.py
    ring_target.py, electrode_region.py
    exact_gds_audit.py, ring_audit.py
    simulation_export.py      Three-layer material-mask conversion
    distribution_metrics.py  Electrode uniformity and spatial statistics
    ...                       Supporting geometry and conflict algorithms
  tests/test_core.py          Synthetic, temporary-file checks
```

Run the checks from this directory after installation:

```powershell
python -B -m unittest discover -s tests -v
```

Tests generate their input GDS files in temporary directories. No experimental dataset, historical output, notebook execution output or persistent cache is included in this distribution.
