---
pretty_name: LAMMPS granular chute flows
tags:
  - granular-flow
  - lammps
  - computational-physics
  - hdf5
configs:
  - config_name: runs
    data_files:
      - split: catalog
        path: v1/runs.csv
---

# LAMMPS granular-flow dataset · v1

The release contains every generated simulation attempt present in the project cache on 5 December 2026. There are **67 HDF5 files, 62 named runs, 5,572 snapshots, and 32,536,512 particle records** (2.48 GB, decimal). Each file can be read on its own with an HDF5 reader. The CSV catalog supplies relative paths, study roles, and file checksums. [Run catalog](v1/runs.csv) · [HDF5 files](v1/runs/)

## Read a trajectory or training profile

The Hub viewer shows the run catalog. The arrays are in the individual HDF5 files. From a project checkout or an empty directory, download the release with the Hugging Face CLI.

```sh
hf download d-jaeger-master/granular-chute-dem --repo-type dataset --include "v1/*" --local-dir dataset
```

From that directory, this example reads one frame and the corresponding run's planar training windows. Reading one frame touches only that part of the trajectory.

```python
from pathlib import Path
import h5py
import pandas as pd

release = Path("dataset/v1")
runs = pd.read_csv(release / "runs.csv")
row = runs.query("role == 'planar_calibration'").iloc[0]

with h5py.File(release / row["file"]) as h:
    mobile = h["particles/type"][:] == 1
    velocity = h["particles/velocity"][0][mobile]  # (mobile grain, xyz), m/s
    inputs = h["planar/inputs"][:]                # (window, depth, 4)
    stress = h["planar/stress"][:]                # (window, depth, 6), Pa
```

For chute labels, select a counterflow run and read `chute_48/velocity`, `chute_48/stress`, and `chute_48/mask`. The notebooks use a small loader for the catalog, profiles, and maps. [Loader](https://github.com/Amitesh2624/granular-chute-benchmark/blob/main/dataset/load.py) · [Scoring notebook](https://github.com/Amitesh2624/granular-chute-benchmark/blob/main/chute_publication_study.ipynb)

## Experimental groups

| Catalog role | Files | Use in the original study |
|---|---:|---|
| `planar_calibration` | 20 | Accepted matched-gravity, lid-speed, and shallow-bed runs. Five windows per run. |
| `planar_screen_attempt` | 5 | Earlier attempts that failed the scalar stationarity screen and were repeated. |
| `chute_development` | 8 | Chute fitting and model selection across four geometries. |
| `historical_holdout` | 2 | Two packings of the 48 × 29 geometry used in the earlier test. |
| `blind_geometry` | 6 | Two packings per new geometry in the frozen prospective test. |
| `probe_tuning` | 6 | One tuning parent, its zero arm, and its four signed arms. |
| `probe_held` | 12 | Three held parents, each with zero and ±4% arms. |
| `exploratory` | 8 | Earlier planar, uniformly inclined, and counterflow trajectories and an extension. |

Use `run_id` to identify a trajectory. It combines the case name and the first 12 hex digits of SHA-256 over the input deck and initial packing or restart bytes. Repeated attempts share a case name. Split by packing seed or geometry according to the question. Keep all retries and related parent/branch trajectories together. Adjacent frames, depths, and time blocks share grains and cannot be counted as independent packings. The six blind labels are now released for reproduction. The original split and eligibility rules are in the code repository at `chute_prospective/protocol.json`.

The catalog records initial packing cells along $x,y,z$, tilt, gravity magnitude, lid load and speed, signed probe amplitude, parent name where applicable, frame count, timestep range and interval, and stationarity flags. Retrieve a physical width or bed height from the chute group. Blank values denote an inapplicable setting or an unavailable screen. A zero probe amplitude identifies an actual zero-force restart.

## Fields and units

All simulations use SI units, grain material density 2,450 kg/m³ and nominal diameter 0.0008 m. Axes are downstream $x$, transverse $y$, and bed-normal $z$. Particle and planar six-component fields are ordered **xx, yy, zz, xy, xz, yz**. The project uses tensile-positive total stress, so compressive normal stresses are negative.

| HDF5 group | Contents |
|---|---|
| `particles/` · all 67 files | `step[frame]`, `box_bounds[frame,xyz,lo/hi]` in m, and fixed `id`, `type`, `diameter` (m), `mass` (kg) on an ascending-ID particle axis. Types 1, 2, 3 denote mobile, glued base and lid grains, respectively. `position` (m), `velocity` (m/s), and `pair_virial` (Pa·m³) have shape (frame, particle, component). The virial is the six values written by LAMMPS `stress/atom NULL pair`. Multiply step by the file attribute `dt_s` for time on that attempt's clock. |
| `planar/` · 28 planar shear files | Each window averages ten consecutive snapshots after skipping the first dump. Incomplete trailing windows are omitted. `steps[window,10]` records the contributing steps. `height` (m) gives 96 depth locations per window. `inputs` holds solids fraction and the three bed-normal velocity gradients (s⁻¹). `stress` is total Cauchy stress (Pa), `covariance` is velocity-fluctuation covariance (m²/s²), and `pressure` is the independent lid load plus mobile overburden (Pa). |
| `chute_48/` · 37 periodic counterflow files | Mean fields after the first dump, interpolated to 48 depth cells. `y` and `z` are cell centers in m. `packing[y,z]`, `velocity[y,z,3]` (m/s), `stress[y,z,3,3]` (Pa), and the Boolean `mask[y,z]` share a grid. The scoring mask uses the central half-span, packing above 0.4, and height above five diameters. `blocks` and `stress_blocks` add an axis of eight consecutive time blocks. `block_counts` gives their frame counts. `block_moments` sums packing and the three packing-weighted velocities over each block after division by cell volume. Group attributes include `width`, `height`, `floor` (m), solver arguments and the map-drift audit. |
| `chute_32/` · 10 development and historical chute files | The same observation fields on the original 32-depth-cell grid, for reproducing the historical fit and holdout. |
| `source/` · all files | Original LAMMPS input deck and log, plus stationarity and applied-load time series where available. Attributes contain SHA-256 digests of initial packings and available restart files. `particles/source_sha256` lists the source dump digests in frame order. |

All 16 numeric dump columns are represented at their stored text precision. The two early, uniformly driven incline runs contain particle trajectories. The counterflow map and mask apply to the periodic drive. Initial packings and binary restarts stay in the raw cache. The separate historical collection of 1,001 shear dumps and the older profile exports have their own formats. The code repository implements coarse graining in `dem_chute_data.py` and counterflow labels in `chute_benchmark.py`.

## Verify or rebuild

From the code repository, the first command checks every release checksum, the run index, and array structure. The second also compares every exported particle value to the original dumps. The third rebuilds to a new directory using the cached runs, the study protocol and the frozen planar bulk-packing estimate. None of these commands requires LAMMPS.

```sh
python dataset/verify.py
python dataset/verify.py --cache dem_generated
python dataset/build.py --output /tmp/chute-dataset-v1 --jobs 4
```
