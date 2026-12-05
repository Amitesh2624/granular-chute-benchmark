"""Export the generated LAMMPS cache as standalone run-level HDF5 files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chute_benchmark as cb
import dem_chute_data as dem


def case_registry(protocol):
    registry = {}

    def add(cases, role):
        for case in cases:
            registry[case["run"]] = (case, role)

    add(dem.MATCHED_CASES + dem.SWEEP_CASES + dem.THIN_CASES, "planar_calibration")
    add(dem.CHUTE_CASES + dem.LONG_CHUTE_CASES, "exploratory")
    add([c for c in dem.LONG_CHUTE_CASES if c["tan_theta"] >= 0.55] + dem.CHUTE_TRAIN_CASES,
        "chute_development")
    add(dem.CHUTE_TEST_CASES, "historical_holdout")
    for key, prefix in [("blind", "blind_"), ("parents", "probe_parent_")]:
        entries = protocol["blind"] if key == "blind" else protocol["probe"]["parents"]
        for entry in entries:
            for c in dem.width_depth_chutes({(entry["width"], entry["depth"]): entry["seeds"]}):
                parent = dict(c, run=prefix + c["run"])
                if key == "blind":
                    add([parent], "blind_geometry")
                    continue
                tuning = c["seed"] == protocol["probe"]["tuning_seed"]
                role = "probe_tuning" if tuning else "probe_held"
                add([parent], role)
                amplitudes = [protocol["probe"]["amplitude"]]
                if tuning:
                    amplitudes.append(protocol["probe"]["half_amplitude"])
                for a in [0., *amplitudes, *[-v for v in amplitudes]]:
                    label = f"{a:+.3f}".replace("+", "p").replace("-", "m").replace(".", "")
                    branch = dict(c, run="probe_branch_" + c["run"] + "_" + label,
                                  parent=parent["run"], probe_amplitude=a)
                    add([branch], role)

    # These five early decks predate the case registry. Verify their seed against packing.data.
    early = [
        ("shear_zero_100", 311, 0., 100, 0.22, 0), ("shear_zero_180", 312, 0., 180, 0.38, 0),
        ("shear_grav_100", 313, 1.5, 100, 0.30, 0), ("incline_26", 419, 9.8, None, None, 26),
        ("incline_30", 420, 9.8, None, None, 30),
    ]
    for run, seed, gravity, load, lid, tilt in early:
        c = dict(run=run, seed=seed, geometry="incline" if tilt else "planar shear",
                 gravity_m_s2=gravity, load_pa=load, lid_m_s=lid, tilt_deg=tilt,
                 packing_cells=(10, 10, 32))
        add([c], "exploratory")
    return registry


def collect_runs(cache, protocol):
    cases = case_registry(protocol)
    entries = []
    for folder in sorted(p for p in cache.iterdir() if p.is_dir() and not p.name.startswith(".")):
        run, digest = folder.name.rsplit("-", 1)
        case, role = cases[run]
        deck = (folder / "in.dem").read_bytes()
        start = folder / ("initial.restart" if b"read_restart " in deck else "packing.data")
        source = start.read_bytes()
        if hashlib.sha256(deck + source).hexdigest()[:12] != digest:
            raise ValueError(f"{folder}: deck / initial state mismatch")
        if case.get("packing_cells") == (10, 10, 32) and dem.make_packing(case).encode() != source:
            raise ValueError(f"{run}: early seed disagrees with packed atoms")
        schedule = list(map(int, re.findall(rb"^run (\d+)\s*$", deck, re.M)))
        interval = int(re.search(rb"^dump fields all custom/gz (\d+) ", deck, re.M)[1])
        settle, drive, production = schedule
        steps = list(range(settle + drive, sum(schedule) + 1, interval))
        files = sorted(folder.glob("output-dem-*.txt.gz"))
        if [p.name for p in files] != [f"output-dem-{i:08d}.txt.gz" for i in steps]:
            raise ValueError(f"{folder}: incomplete dump sequence")
        first_parent = case.get("start_from", {}).get("run", case.get("parent"))
        row = dict(run_id=folder.name, run=run, role=role, geometry=case["geometry"],
                   counterflow=bool(case.get("counterflow")), seed=case["seed"],
                   packing_x=case["packing_cells"][0], packing_y=case["packing_cells"][1],
                   packing_z=case["packing_cells"][2], gravity_m_s2=case["gravity_m_s2"],
                   tilt_deg=case.get("tilt_deg", 0.), load_pa=case.get("load_pa"),
                   lid_m_s=case.get("lid_m_s"), probe_amplitude=case.get("probe_amplitude"),
                   parent_run=first_parent, frames=len(steps), first_step=steps[0], last_step=steps[-1],
                   step_interval=interval, dt_s=float(re.search(rb"^timestep (\S+)", deck, re.M)[1]),
                   scalar_passed=None)
        if (folder / "stationarity.txt").exists():
            audit = dem.monitor_stats(folder / "stationarity.txt",
                                      dict(case, settle_steps=settle, drive_steps=drive))
            row["scalar_passed"] = bool(audit["passed"])
        entries.append((folder, case, row))

    # The study takes the first passing attempt and requires both gravities of a matched pair.
    selected = {}
    for _, case, row in sorted(entries, key=lambda item: item[2]["first_step"]):
        if row["role"] == "planar_calibration" and row["scalar_passed"]:
            selected.setdefault(row["run"], row["run_id"])
    for case in dem.MATCHED_CASES:
        pair = [c["run"] for c in dem.MATCHED_CASES
                if (c["seed"], c["load_pa"]) == (case["seed"], case["load_pa"])]
        if not all(run in selected for run in pair):
            for run in pair:
                selected.pop(run, None)
    for _, case, row in entries:
        if row["role"] == "planar_calibration" and row["run_id"] != selected.get(row["run"]):
            row["role"] = "planar_screen_attempt"
    return entries


def store(group, name, array, units=None):
    data = group.create_dataset(name, data=array, compression="gzip", compression_opts=2,
                                shuffle=True, fletcher32=True)
    if units:
        data.attrs["units"] = units
    return data


def export_particles(group, files):
    columns = ["id", "type", "x", "y", "z", "vx", "vy", "vz", "diameter", "mass",
               *dem.VIRIAL_COLUMNS]
    hashes, steps, boxes = [], [], []
    for index, path in enumerate(files):
        content = path.read_bytes()
        hashes.append(hashlib.sha256(content).hexdigest().encode())
        stream = BytesIO(gzip.decompress(content))
        head = [stream.readline().decode().split() for _ in range(9)]
        if (head[0] != ["ITEM:", "TIMESTEP"] or head[2] != ["ITEM:", "NUMBER", "OF", "ATOMS"]
                or head[4][:3] != ["ITEM:", "BOX", "BOUNDS"] or head[8] != ["ITEM:", "ATOMS", *columns]):
            raise ValueError(f"Unexpected header in {path}")
        step = int(head[1][0])
        if path.name != f"output-dem-{step:08d}.txt.gz":
            raise ValueError(f"Step mismatch in {path}")
        steps.append(step)
        boxes.append(np.array(head[5:8], dtype=float))
        atoms = np.loadtxt(stream, ndmin=2)
        count = int(head[3][0])
        if atoms.shape != (count, len(columns)) or not np.isfinite(atoms).all():
            raise ValueError(f"Incomplete particle field in {path}")
        atoms = atoms[np.argsort(atoms[:, 0])]
        static = atoms[:, [0, 1, 8, 9]]
        if index == 0:
            if (len(np.unique(static[:, 0])) != count or
                    not np.array_equal(static[:, :2], static[:, :2].astype(int))):
                raise ValueError(f"Invalid particle IDs/types in {path}")
            reference = static.copy()
            group.attrs["boundary"] = " ".join(head[4][3:])
            for col, name, unit in zip(reference.T, ("id", "type", "diameter", "mass"),
                                       ("1", "1", "m", "kg"), strict=True):
                store(group, name, col.astype(int) if name in ("id", "type") else col, unit)
            for name, width, unit in [("position", 3, "m"), ("velocity", 3, "m/s"),
                                      ("pair_virial", 6, "Pa m^3")]:
                data = group.create_dataset(name, (len(files), count, width), dtype="f8",
                                            chunks=(1, count, width), compression="gzip",
                                            compression_opts=1, shuffle=True, fletcher32=True)
                data.attrs["units"] = unit
        elif not np.array_equal(reference, static) or group.attrs["boundary"] != " ".join(head[4][3:]):
            raise ValueError(f"Particle identity/properties or boundaries changed in {path}")
        group["position"][index] = atoms[:, 2:5]
        group["velocity"][index] = atoms[:, 5:8]
        group["pair_virial"][index] = atoms[:, 10:]
    store(group, "step", steps, "timestep")
    store(group, "box_bounds", boxes, "m")
    group.create_dataset("source_sha256", data=np.asarray(hashes, dtype="S64"))
    group["pair_virial"].attrs["components"] = "xx yy zz xy xz yz"
    return len(reference)


def export_run(job):
    folder, case, row, target, packing = job
    files = sorted(folder.glob("output-dem-*.txt.gz"))
    dest = target / "runs" / (row["run_id"] + ".h5")
    with h5py.File(dest, "w") as h:
        row["atoms"] = export_particles(h.create_group("particles"), files)
        source = h.create_group("source")
        for name in ("in.dem", "log.lammps", "stationarity.txt", "probe_load.txt"):
            if (folder / name).exists():
                source.create_dataset(name, data=(folder / name).read_bytes())
        for name in ("initial.restart", "final.restart", "packing.data"):
            if (folder / name).exists():
                source.attrs[name + "_sha256"] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        row["map_passed"] = None
        if case["geometry"] == "planar shear":
            fields = dem.read_planar_windows(case, {"dumps": str((folder / "output-dem-*.txt.gz").relative_to(ROOT))})
            group = h.create_group("planar")
            for key, unit in [("height", "m"), ("stress", "Pa"), ("pressure", "Pa"),
                              ("inputs", "1, 1/s, 1/s, 1/s"), ("covariance", "m^2/s^2")]:
                store(group, key, fields[key], unit)
            n = len(fields["inputs"])
            window = dem.DUMPS_PER_WINDOW
            store(group, "steps", h["particles/step"][1:1+n*window].reshape(n, window), "timestep")
        if row["counterflow"]:
            depths = [48, 32] if row["role"] in ("chute_development", "historical_holdout") else [48]
            for depth in depths:
                obs = cb.chute_observation(case, files[1:], dem.DIAMETER_M, dem.SOLID_DENSITY, packing, nz=depth)
                group = h.create_group(f"chute_{depth}")
                for key, unit in [("y", "m"), ("z", "m"), ("mask", "1"), ("packing", "1"),
                                  ("velocity", "m/s"), ("blocks", "m/s"), ("stress", "Pa"),
                                  ("stress_blocks", "Pa"), ("block_counts", "frames"),
                                  ("block_moments", "1, m/s, m/s, m/s")]:
                    store(group, key, obs[key], unit)
                group.attrs.update({key: obs[key] for key in ("width", "height", "floor", "solver_args")})
                group.attrs.update(obs["audit"])
                if depth == 48:
                    row["map_passed"] = obs["audit"]["map_passed"]
        h.attrs.update({k: v for k, v in row.items() if v is not None})
        h.attrs["schema_version"] = 1
        h.attrs["diameter_m"] = dem.DIAMETER_M
        h.attrs["solid_density_kg_m3"] = dem.SOLID_DENSITY
        h.attrs["chute_reference_packing"] = packing
    row["file"] = "runs/" + dest.name
    with dest.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        row["sha256"] = digest.hexdigest()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/v1")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists():
        parser.error(f"{target} already exists. Choose a new --output directory for a rebuild.")
    os.chdir(ROOT)
    dem.ROOT = ROOT
    study = ROOT / "chute_prospective"
    protocol = json.loads((study / "protocol.json").read_text())
    packing = json.loads((study / "blind_manifest.json").read_text())["packing"]
    runs = collect_runs(ROOT / "dem_generated", protocol)
    if not runs:
        raise ValueError("No cached runs found")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".dataset-build-") as temporary:
        stage = Path(temporary) / "release"
        (stage / "runs").mkdir(parents=True)
        jobs = [(folder, case, row, stage, packing) for folder, case, row in runs]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = []
            for row in pool.map(export_run, jobs):
                rows.append(row)
                print(f"{len(rows)}/{len(runs)} {row['run_id']}", flush=True)
        with (stage / "runs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(target)


if __name__ == "__main__":
    main()
