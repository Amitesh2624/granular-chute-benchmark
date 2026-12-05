# Prospective chute study

The protocol freezes the blind case list, model roster, stationarity criteria and probe amplitude rule. Run from the repository root with the numerical Python environment and the existing LAMMPS executable on the path.

```sh
python chute_prospective/run.py freeze
python chute_prospective/run.py blind --jobs 6
python chute_prospective/run.py probe --jobs 6
python chute_prospective/report.py
```

The blind stage verifies the hashes of the forward predictions before opening or generating target dumps. The forward model builds the nominal depth from the prescribed initial packing and the packing fraction estimated in planar calibration. Observed packing selects the physical scoring mask.

On the widest geometry, the first 48-depth-cell solves flagged the axial convergence threshold for most closures. The refinement check uses the same case metadata and can run before scoring the blind labels.

```sh
python chute_prospective/fine_grid.py freeze
python chute_prospective/fine_grid.py score
python chute_prospective/report.py
```

## Reproduce the released results

The current scoring notebook reads precomputed DEM fields from the HDF5 release and verifies the frozen forecast hashes. The simulation runner fits its calibrations from the original raw inputs using the shared Python module. [Scoring notebook](../chute_publication_study.ipynb) · [Dataset card](../dataset/README.md) · [Calibration](../chute_calibration.py)

The blind manifest records the source bytes at the time of the forecast freeze. The notebook and runner from that revision are archived in gzip format. Decompress either file before comparing its SHA-256 to the manifest. To inspect the original executed development ablations in Jupyter, decompress the notebook to a new filename in the project root.

```sh
gzip -dc chute_prospective/frozen_sources/chute_publication_study.ipynb.gz > development_at_freeze.ipynb
```

[Frozen source files](frozen_sources/) · [Original source and prediction hashes](blind_manifest.json)
