# Predicting secondary flow in granular chutes

This project learns a constitutive law from planar discrete element method (DEM) simulations and tests whether it predicts the weaker vortices that form across a granular chute. The original planar tensor correction gave the lowest mean transverse velocity error on the blind geometries. A material-refitted axial law gave better downstream velocities.

## What the blind test found

Ten models predicted six fresh LAMMPS packings before their DEM fields were opened. The test covered three new width–depth pairs (28 × 33, 52 × 33, and 64 × 21 initial packing cells), one contact material, and one slope, $\tan\theta=0.60$. All six packings passed both stationarity checks. Errors below are RMSE in mm/s on the same dense central cells, averaged equally across packings within each geometry and then across geometries. [Protocol](chute_prospective/protocol.json) · [Full ten-model scorecard](chute_prospective/RESULTS.md)

| Closure in the common solver | Transverse RMSE | Downstream RMSE | Converged at 48 depth cells |
|---|---:|---:|---:|
| Original planar tensor | **1.641** | 79.635 | 4/6 |
| Material-matched tensor | 1.647 | 79.255 | 4/6 |
| Tensor with solver-fitted correction | 1.648 | 79.635 | 4/6 |
| Published Kim–Kamrin coefficients | 1.794 | 102.559 | 6/6 |
| Material-refitted axial law with tensor stress and viscosity | 1.819 | **66.624** | 4/6 |

The original tensor reduced transverse error by 8.5% relative to the published coefficients in this solver. Several axial solves missed the convergence threshold on the widest, shallowest chute. With the frozen 80-depth-cell predictions substituted there, all four models checked converged, and the tensor still led at 1.645 mm/s versus 1.791 for the published coefficients. The signed-force pilot exposed a limitation. On two held wide packings, the tensor predicted the direction of the resolved left-loop circulation response, but DEM measured gains 9.0 and 9.7 times as large. Broader claims require the multi-slope and external-geometry tests in the specification. [Blind and pilot results](chute_prospective/RESULTS.md) · [Research specification](CHUTE_PUBLICATION_SPEC.md)

## Theory in brief

Coarse graining gives the solids fraction, velocity gradients, velocity-fluctuation covariance, and total stress (contact plus kinetic). For grain diameter $d$, solid density $\rho_s$, shear rate $\dot\gamma$, and positive pressure $p$, the inertial number is $I=d\dot\gamma/\sqrt{p/\rho_s}$. The original tensor model fits the residual deviatoric stress of the Kim–Kamrin law on 20 screened planar runs. The correction uses the strain rate, spin, and velocity fluctuations. [Kim & Kamrin (2023)](https://doi.org/10.3389/fphy.2023.1092233) · [Closure implementation](chute_benchmark.py)

The steady solver first predicts downstream flow under hydrostatic pressure. Spatial changes in the normal-stress difference $N_2=\sigma_{zz}-\sigma_{yy}$ and the shear stress $\sigma_{yz}$ then drive cross-plane circulation against an effective viscosity. With $y$ across the bed and $z$ pointing away from it, the interior stress forcing in the curl equation is

$$
\partial_y\partial_z N_2 + (\partial_y^2-\partial_z^2)\sigma_{yz}.
$$

## Data and notebooks

The [dataset card](dataset/README.md) describes **67 cached attempts, 5,572 snapshots, and 32,536,512 particle records**. Each HDF5 file contains a full trajectory and its run metadata. The release also includes planar profiles and counterflow maps, stress tensors, time blocks, and scoring masks. The older shear-gravity archive and legacy profiles are separate collections. [Run catalog](dataset/v1/runs.csv) · [Legacy shear processing](sheargravity/coarse_grain_3d.py) · [Legacy inputs and profiles](legacy/)

A fresh clone includes the run catalog and frozen predictions. The HDF5 release is available on the [Hugging Face dataset page](https://huggingface.co/datasets/d-jaeger-master/granular-chute-dem). From the project root, using Python 3.10 and the Hugging Face CLI, run

```sh
python -m pip install -r requirements.txt
hf download d-jaeger-master/granular-chute-dem --repo-type dataset --include "v1/*" --local-dir dataset
python dataset/verify.py
python -m jupyterlab
```

1. Fit the planar closures and reproduce the historical and development comparisons. [Constitutive learning](constitutive_learning.ipynb)
2. Rescore the frozen forecasts against the released fields, inspect the wide-chute map, and measure the signed loop gains. [Blind comparison and force pilot](chute_publication_study.ipynb)

Both notebooks run from the packaged dataset. The local raw cache under `dem_generated/` also holds initial packings and restart files for simulator reruns. [Prospective workflow](chute_prospective/README.md)
