"""LAMMPS inputs, cache checks, and particle coarse graining for the chute benchmark."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path.cwd()
LAMMPS_EXECUTABLE = os.environ.get("LAMMPS_EXECUTABLE")
N_GRID = 96
ETA = np.linspace(0, 1, N_GRID)
VELOCITIES = ("vx", "vy", "vz")
DUMPS_PER_WINDOW = 10

DIAMETER_M = 0.0008
SOLID_DENSITY = 2450.0
DT = 2e-6
SETTLE_STEPS = 20_000
DRIVE_STEPS = 65_000
N_SNAPSHOTS = 48
SAMPLE_EVERY = 1_000
DEM_ROOT = ROOT / "dem_generated"

def make_packing(case):
    """Seed a jittered, polydisperse HCP bed and tag its glued rough walls."""
    rng = np.random.default_rng(case["seed"])
    spacing = 1.13 * DIAMETER_M
    nx, ny, nz = case.get("packing_cells", (10, 10, 32))
    k, j, i = np.indices((nz, ny, nx)).reshape(3, -1)
    lx = nx * spacing
    ly = ny * spacing * np.sqrt(3) / 2
    top = case["geometry"] == "planar shear"
    keep = np.ones(len(k), dtype=bool) if top else k < nz - 2
    k, j, i = k[keep], j[keep], i[keep]
    xyz = np.column_stack([
        spacing * (i + 0.5 * (j % 2) + 0.5 * (k % 2)),
        spacing * np.sqrt(3) / 2 * (j + (k % 2) / 3),
        spacing * np.sqrt(2 / 3) * k + 2 * DIAMETER_M,
    ])
    xyz += rng.uniform(-0.025, 0.025, size=xyz.shape) * DIAMETER_M
    xyz[:, :2] %= [lx, ly]
    diameters = DIAMETER_M * rng.uniform(0.87, 1.13, size=len(k))
    types = np.where(k < 2, 2, np.where(k >= nz - 2, 3, 1))
    atoms = np.column_stack([np.arange(1, len(k) + 1), types, diameters,
                             np.full(len(k), SOLID_DENSITY), xyz])
    lz = 0.10
    header = (f"Jittered granular bed\n\n{len(k)} atoms\n3 atom types\n\n"
              f"0 {lx:.12g} xlo xhi\n0 {ly:.12g} ylo yhi\n"
              f"0 {lz:.12g} zlo zhi\n\nAtoms # sphere\n")
    packing = StringIO()
    packing.write(header + "\n")
    np.savetxt(packing, atoms, fmt="%d %d %.10g %.8g %.10g %.10g %.10g")
    if case.get("initial_chute_speed"):
        # Analytic streamwise start with the symmetry of the counterflow forcing.
        fraction = np.clip((xyz[:, 2] - 3.5 * DIAMETER_M) / (nz * spacing), 0, 1)
        stream = -case["initial_chute_speed"] * np.cos(2 * np.pi * xyz[:, 1] / ly)
        speed = stream * (1 - (1 - fraction)**1.5) * (types == 1)
        velocities = np.column_stack((atoms[:, 0], speed, np.zeros((len(atoms), 5))))
        packing.write("\nVelocities\n\n")
        np.savetxt(packing, velocities, fmt="%d %.10g %.10g %.10g %.10g %.10g %.10g")
    return packing.getvalue()


def input_deck(case):
    settle_steps = case.get("settle_steps", SETTLE_STEPS)
    drive_steps = case.get("drive_steps", DRIVE_STEPS)
    sample_every = case.get("sample_every", SAMPLE_EVERY)
    snapshots = case.get("snapshots", N_SNAPSHOTS)
    planar = case["geometry"] == "planar shear"
    gravity = case["gravity_m_s2"]
    tilt = case.get("tilt_deg", 0.0)
    drive_gravity = f"fix body mobile gravity {gravity:g} chute {tilt:g}" if gravity else ""
    settle_gravity = f"fix body mobile gravity {gravity:g} chute 0" if gravity else ""
    counterflow = case.get("counterflow", False)
    reset_gravity = "unfix body\n" + drive_gravity if gravity and tilt else ""
    if counterflow:
        normal = gravity * np.cos(np.deg2rad(tilt))
        downslope = gravity * np.sin(np.deg2rad(tilt))
        settle_gravity = f"fix body mobile gravity {normal:.12g} chute 0"
        reset_gravity = f"""
variable sign atom "2.0*((y>=0.25*ly)&&(y<0.75*ly))-1.0"
variable drive atom "mass*{downslope:.12g}*v_sign"
fix stream mobile addforce v_drive 0.0 0.0
"""
    if "probe_amplitude" in case:
        if not counterflow or "start_restart" not in case:
            raise ValueError("The transverse-force probe requires a counterflow restart.")
        floor, height = case["probe_floor"], case["probe_height"]
        amplitude = case["probe_amplitude"] * normal
        period = case["monitor_block"]
        reset_gravity += f"""
variable probe_depth atom "(z-{floor:.16g})/{height:.16g}"
variable probe_y atom "mass*({amplitude:.16g})*sin(6.283185307179586*y/ly)*sin(3.141592653589793*v_probe_depth)^2*(v_probe_depth>0)*(v_probe_depth<1)"
fix probe mobile addforce 0.0 v_probe_y 0.0
compute probe_sum mobile reduce sum v_probe_y
fix probe_load all ave/time 100 {period // 100} {period} c_probe_sum file probe_load.txt
"""
    lid = ""
    drive_lid = ""
    thermo = "step atoms c_speed2"
    if planar:
        lid = f"""
group lid type 3
variable pressure equal fcm(lid,z)/(lx*ly)
variable lid_raw equal (v_pressure-{case['load_pa']:g})*lx*ly/0.15
variable lid_vz equal 0.05*v_lid_raw/sqrt(0.05^2+v_lid_raw^2)
variable zero equal 0
fix lid_move lid move variable NULL NULL NULL v_zero v_zero v_lid_vz units box
"""
        drive_lid = f"""
unfix lid_move
variable lid_vx equal {case['lid_m_s']:g}
fix lid_move lid move variable NULL NULL NULL v_lid_vx v_zero v_lid_vz units box
"""
        thermo += " v_pressure"
    block = case.get("monitor_block")
    monitor = ""
    if block:
        monitor = f"""
compute streamwise mobile reduce ave vx
compute lid_height lid reduce ave z
fix monitor all ave/time 100 {block // 100} {block} c_speed2 c_streamwise c_lid_height file stationarity.txt
"""
    if counterflow and block:
        monitor = f"""
variable vx_signed atom "vx*v_sign"
compute streamwise mobile reduce ave v_vx_signed
compute lid_height mobile reduce ave z
fix monitor all ave/time 100 {block // 100} {block} c_speed2 c_streamwise c_lid_height file stationarity.txt
"""
    deck = f"""# Granular shear or chute flow in the layer-normal frame
units si
dimension 3
boundary p p f
atom_style sphere
newton off
comm_modify vel yes
read_data packing.data
pair_style gran/hooke/history 1600.0 800.0 50000.0 0.0 0.4 1 limit_damping
pair_coeff * *
neighbor 0.00032 bin
neigh_modify every 1 delay 0 check yes
timestep {DT:g}
group mobile type 1
fix integrate mobile nve/sphere
fix catch mobile wall/gran hooke/history 1600.0 800.0 50000.0 0.0 0.4 1 zplane 0.0008 NULL
{lid}
{settle_gravity}
variable speed2 atom vx*vx+vy*vy+vz*vz
compute speed2 mobile reduce ave v_speed2
compute stress all stress/atom NULL pair
thermo {4 * sample_every}
thermo_style custom {thermo}
run {settle_steps}
{reset_gravity}
{drive_lid}{monitor}
run {drive_steps}
dump fields all custom/gz {sample_every} output-dem-*.txt.gz id type x y z vx vy vz diameter mass c_stress[1] c_stress[2] c_stress[3] c_stress[4] c_stress[5] c_stress[6]
dump_modify fields pad 8
run {(snapshots - 1) * sample_every}
"""
    if "start_restart" in case:
        # read_restart restores the granular pair style and its contact history.
        start = deck.index("units si")
        after_pair = deck.index("neighbor ")
        deck = deck[:start] + """newton off
read_restart initial.restart
reset_timestep 0
comm_modify vel yes
""" + deck[after_pair:]
    return deck


def generate_dem(case):
    restart = case.get("start_restart")
    packing = (Path(restart).read_bytes() if restart else
               (packing_from_dump(case["start_dump"]) if "start_dump" in case else make_packing(case)).encode())
    deck = input_deck(case)
    if case.get("write_checkpoint"):
        deck += "write_restart final.restart\n"
    digest = hashlib.sha256(deck.encode() + packing).hexdigest()[:12]
    directory = DEM_ROOT / f"{case['run']}-{digest}"
    first_step = case.get("settle_steps", SETTLE_STEPS) + case.get("drive_steps", DRIVE_STEPS)
    every = case.get("sample_every", SAMPLE_EVERY)
    snapshots = case.get("snapshots", N_SNAPSHOTS)
    if snapshots < 2 or every < 1 or first_step % every:
        raise ValueError("Use at least two snapshots and align the first output step with the dump interval.")
    expected = [f"output-dem-{step:08d}.txt.gz"
                for step in range(first_step, first_step + snapshots * every, every)]

    def complete(folder):
        snapshots = sorted(folder.glob("output-dem-*.txt.gz"))
        return ((folder / "log.lammps").is_file()
                and (not case.get("monitor_block") or (folder / "stationarity.txt").is_file())
                and ("probe_amplitude" not in case or (folder / "probe_load.txt").is_file())
                and (not case.get("write_checkpoint") or (folder / "final.restart").is_file())
                and [path.name for path in snapshots] == expected
                and all(path.stat().st_size > 0 for path in snapshots))

    status = "cached"
    if not complete(directory):
        candidates = (LAMMPS_EXECUTABLE,) if LAMMPS_EXECUTABLE else ("lmp", "lammps")
        executable = next((path for name in candidates if (path := shutil.which(name))), None)
        if executable is None:
            raise RuntimeError("Install LAMMPS or set LAMMPS_EXECUTABLE to its path.")
        if directory.exists():
            raise RuntimeError(f"Incomplete cache at {directory}. Move it aside and rerun.")

        with TemporaryDirectory(dir=DEM_ROOT, prefix=f".{case['run']}-") as tmp:
            stage = Path(tmp)
            (stage / ("initial.restart" if restart else "packing.data")).write_bytes(packing)
            (stage / "in.dem").write_text(deck)
            result = subprocess.run(
                [executable, "-in", "in.dem", "-log", "log.lammps", "-screen", "none", "-nonbuf"],
                cwd=stage, capture_output=True, text=True, timeout=case.get("timeout_s", 900),
            )
            if result.returncode or not complete(stage):
                log = stage / "log.lammps"
                tail = "\n".join(log.read_text().splitlines()[-20:]) if log.exists() else ""
                raise RuntimeError(f"LAMMPS failed for {case['run']}\n{tail}\n{result.stderr}")
            try:
                stage.rename(directory)
            except OSError:
                if not complete(directory):
                    raise
        status = "generated"

    spec = dict(run=case["run"], geometry=case["geometry"],
                gravity="on" if case["gravity_m_s2"] else "off",
                dumps=str((directory / "output-dem-*.txt.gz").relative_to(ROOT)),
                diameter_m=DIAMETER_M, wall_types=(2, 3),
                free_surface=case["geometry"] == "incline")
    thermo_rows = {}
    for line in (directory / "log.lammps").read_text().splitlines():
        columns = line.split()
        if len(columns) in (3, 4) and columns[0].isdigit() and columns[1].isdigit():
            thermo_rows[int(columns[0])] = float(columns[2])
    last_step = first_step + (snapshots - 1) * every
    diagnostics = dict(
        first_rms_speed_m_s=np.sqrt(thermo_rows[first_step]),
        last_rms_speed_m_s=np.sqrt(thermo_rows[last_step]),
    )
    return spec, status, diagnostics

VIRIAL_COLUMNS = tuple(f"c_stress[{i}]" for i in range(1, 7))


def read_dump(path):
    open_dump = gzip.open if path.suffix == ".gz" else open
    with open_dump(path, "rt") as handle:
        if handle.readline().strip() != "ITEM: TIMESTEP":
            raise ValueError(f"{path}: expected a LAMMPS custom dump")
        step = int(handle.readline())
        if handle.readline().strip() != "ITEM: NUMBER OF ATOMS":
            raise ValueError(f"{path}: missing atom count")
        count = int(handle.readline())
        bounds_header = handle.readline().split()
        if bounds_header[:3] != ["ITEM:", "BOX", "BOUNDS"] or len(bounds_header) != 6:
            raise ValueError(f"{path}: expected orthogonal box bounds")
        bounds = np.array([list(map(float, handle.readline().split())) for _ in range(3)])
        header = handle.readline().split()
        needed = ("type", "z", "diameter", *VELOCITIES, *VIRIAL_COLUMNS)
        if bounds.shape != (3, 2) or np.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError(f"{path}: invalid box bounds")
        if header[:2] != ["ITEM:", "ATOMS"] or not set(needed).issubset(header[2:]):
            raise ValueError(f"{path}: expected atom columns {needed}")
        atoms = np.loadtxt(handle, usecols=[header[2:].index(k) for k in needed], ndmin=2)
    if len(atoms) != count or not np.isfinite(atoms).all():
        raise ValueError(f"{path}: incomplete or nonfinite atom data")
    return step, np.prod(bounds[:2, 1] - bounds[:2, 0]), atoms


def coarse_grain_mobile(path, atoms, area, diameter, free_surface=False,
                        include_fluctuations=False):
    if len(atoms) == 0 or (atoms[:, 2] <= 0).any():
        raise ValueError(f"{path}: expected mobile particles with positive diameters")
    z = atoms[:, 1]
    radii = atoms[:, 2] / 2
    volume = (4 * np.pi / 3) * radii**3
    top = np.quantile(z, 0.995) if free_surface else z.max()
    lower, upper = z.min() + 4 * diameter, top - 4 * diameter
    if lower >= upper:
        raise ValueError(f"{path}: the wall trim leaves no interior")
    z_m = lower + (upper - lower) * ETA

    # Evaluate slabs on a padded grid at twice the output resolution.
    dz = (z_m[1] - z_m[0]) / 2
    half_width = 2 * diameter
    pad = int(half_width / dz)
    left_pad = right_pad = pad
    if include_fluctuations:
        # Extend the mean-velocity grid to every mobile grain center.
        left_pad = max(pad, int(np.ceil((lower - z.min()) / dz)))
        right_pad = max(pad, int(np.ceil((z.max() - upper) / dz)))
    last_output = 2 * (N_GRID - 1)
    grid = lower + dz * np.arange(-left_pad, last_output + right_pad + 1)
    near_output = slice(left_pad - pad, left_pad + last_output + pad + 1)
    first = np.ceil((z - radii - half_width - grid[0]) / dz).astype(int)
    max_candidates = int(np.ceil(2 * (half_width + radii.max()) / dz)) + 1
    candidates = first[:, None] + np.arange(max_candidates)
    particle, offset = np.nonzero((candidates >= 0) & (candidates < len(grid)))
    slab = candidates[particle, offset]

    # Integral of the spherical cross section between the two slab faces.
    delta = grid[slab] - z[particle]
    lo = np.clip((delta - half_width) / radii[particle], -1, 1)
    hi = np.clip((delta + half_width) / radii[particle], -1, 1)
    fraction = 0.25 * (hi - lo) * (3 - hi**2 - hi * lo - lo**2)
    weight = fraction * volume[particle]

    def sum_by_slab(values):
        return np.bincount(slab, weights=values, minlength=len(grid))

    slab_volume = area * (2 * half_width)
    solid_volume = sum_by_slab(weight)
    if (solid_volume <= 0).any():
        raise ValueError(f"{path}: an interior slab has no mobile solid volume")
    phi = solid_volume / slab_volume
    velocity = np.column_stack([
        sum_by_slab(weight * atoms[particle, i]) / solid_volume for i in range(3, 6)
    ])
    stress = np.column_stack([
        sum_by_slab(fraction * atoms[particle, i]) / slab_volume for i in range(6, 12)
    ])

    q = np.abs(np.arange(-pad, pad + 1) * dz / half_width)
    kernel = (1 + 3 * q) * (1 - q)**3
    kernel /= kernel.sum()

    def smooth(field):
        values = field[near_output]
        return np.apply_along_axis(
            lambda column: np.convolve(column, kernel, mode="valid")[::2], 0, values,
        )

    phi_profile = smooth(phi)
    gradients = np.gradient(smooth(velocity), z_m, axis=0, edge_order=2)
    inputs = np.column_stack([phi_profile, gradients])
    stress_profile = smooth(stress)
    if not include_fluctuations:
        return z_m, inputs, stress_profile

    mean_velocity = np.apply_along_axis(
        lambda column: np.convolve(np.pad(column, pad, mode="edge"), kernel, mode="valid"),
        0, velocity,
    )
    mean_at_particles = np.column_stack([np.interp(z, grid, component)
                                          for component in mean_velocity.T])
    peculiar = atoms[:, 3:6] - mean_at_particles
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    weighted_moments = np.column_stack([
        sum_by_slab(weight * peculiar[particle, i] * peculiar[particle, j]) / slab_volume
        for i, j in pairs
    ])
    moments_profile = smooth(weighted_moments)
    covariance = moments_profile / phi_profile[:, None]
    kinetic_stress = -SOLID_DENSITY * moments_profile
    return z_m, inputs, stress_profile, covariance, kinetic_stress

MATCHED_SEEDS = (711, 729, 743)
MATCHED_LOADS_PA = (100, 180)
MATCHED_GRAVITIES = (0.0, 1.5)
MATCHED_DRIVE_STEPS = 240_000
MATCHED_LONG_DRIVE_STEPS = 540_000
MATCHED_SAMPLE_EVERY = 2_000
MATCHED_SNAPSHOTS = 51
MATCHED_MONITOR_BLOCK = 20_000

MATCHED_CASES = [
    dict(run=f"matched_p{load}_g{gravity:g}_s{seed}",
         geometry="planar shear", load_pa=load, gravity_m_s2=gravity,
         lid_m_s=0.38, seed=seed, packing_cells=(8, 8, 30),
         settle_steps=20_000, drive_steps=MATCHED_DRIVE_STEPS,
         sample_every=MATCHED_SAMPLE_EVERY, snapshots=MATCHED_SNAPSHOTS,
         monitor_block=MATCHED_MONITOR_BLOCK)
    for seed in MATCHED_SEEDS
    for load in MATCHED_LOADS_PA
    for gravity in MATCHED_GRAVITIES
]

SPEED_DRIFT_LIMIT = 0.10
HEIGHT_DRIFT_LIMIT = 0.02


def monitor_stats(path, case):
    start = case["settle_steps"] + case["drive_steps"]
    data = np.loadtxt(path, ndmin=2)
    windows = data[data[:, 0] >= start + case["monitor_block"]]
    if len(windows) < 4:
        raise ValueError(f"{case['run']}: need at least four production monitor blocks")
    first, last = windows[:2, 1:].mean(axis=0), windows[-2:, 1:].mean(axis=0)
    first[0], last[0] = np.sqrt(first[0]), np.sqrt(last[0])
    rms_drift, vx_drift, lid_drift = np.abs(last - first) / np.maximum(np.abs(first), 1e-8)
    stationary = max(rms_drift, vx_drift) <= SPEED_DRIFT_LIMIT and lid_drift <= HEIGHT_DRIFT_LIMIT
    return dict(rms_speed_first_m_s=first[0], rms_speed_last_m_s=last[0],
                rms_speed_drift=rms_drift, mean_vx_drift=vx_drift,
                lid_height_drift=lid_drift, passed=stationary)


def run_screened_case(case):
    durations = (case["drive_steps"], MATCHED_LONG_DRIVE_STEPS)
    for drive_steps in durations:
        attempt = dict(case, drive_steps=drive_steps)
        spec, status, _ = generate_dem(attempt)
        directory = (ROOT / spec["dumps"]).parent
        verdict = monitor_stats(directory / "stationarity.txt", attempt)
        print(f"{case['run']}: {status}, {drive_steps:,} driven steps, "
              f"stationarity {'pass' if verdict['passed'] else 'drift'}", flush=True)
        if verdict["passed"]:
            break
    return spec, verdict, drive_steps

def independent_pressure(z_grid, mobile, area, case):
    radii = mobile[:, 2] / 2
    q = np.clip((z_grid[None, :] - mobile[:, 1, None]) / radii[:, None], -1, 1)
    fraction_above = 0.5 - 0.75 * q + 0.25 * q**3
    mass = SOLID_DENSITY * (4 * np.pi / 3) * radii**3
    mass_per_area = (mass[:, None] * fraction_above).sum(axis=0) / area
    return case["load_pa"] + case["gravity_m_s2"] * mass_per_area

CHUTE_TANGENTS = (0.50, 0.55)
CHUTE_SEEDS = (821, 839)
SWEEP_SPEEDS_M_S = (0.14, 0.72)
RERUN_DRIFTING_CHUTES = False

SWEEP_CASES = [
    dict(run=f"sweep_u{speed:g}_s{seed}", geometry="planar shear", seed=seed,
         gravity_m_s2=0.0, load_pa=100, lid_m_s=speed, packing_cells=(8, 8, 30),
         settle_steps=20_000, drive_steps=460_000 if speed < 0.2 else 260_000,
         sample_every=2_000, snapshots=51, monitor_block=20_000)
    for speed in SWEEP_SPEEDS_M_S for seed in MATCHED_SEEDS
]
CHUTE_CASES = [
    dict(run=f"chute_tan{tangent:g}_s{seed}", geometry="incline",
         counterflow=True, gravity_m_s2=9.8, tilt_deg=np.degrees(np.arctan(tangent)),
         seed=seed, tan_theta=tangent, packing_cells=(8, 40, 27),
         settle_steps=40_000, drive_steps=300_000, sample_every=2_000,
         snapshots=81, monitor_block=20_000)
    for tangent, seed in zip(CHUTE_TANGENTS, CHUTE_SEEDS, strict=True)
]

def run_benchmark_case(case):
    durations = [case["drive_steps"]]
    if not case.get("counterflow") or RERUN_DRIFTING_CHUTES:
        extra = 180_000 if case.get("counterflow") else 160_000
        durations.append(case["drive_steps"] + extra)
    for duration in durations:
        attempt = dict(case, drive_steps=duration)
        spec, status, _ = generate_dem(attempt)
        path = (ROOT / spec["dumps"]).parent / "stationarity.txt"
        verdict = monitor_stats(path, attempt)
        print(f"{case['run']}: {status}, {duration:,} driven steps, "
              f"stationarity {'pass' if verdict['passed'] else 'drift'}", flush=True)
        if verdict["passed"]:
            break
    return spec, verdict, duration


def packing_from_dump(path):
    """Recreate a kinematic start. Angular velocities and contact history are reset."""
    with gzip.open(path, "rt") as handle:
        header = [handle.readline().split() for _ in range(9)]
        bounds = np.array(header[5:8], dtype=float)
        names = header[8][2:]
        keys = ("id", "type", "diameter", "mass", "x", "y", "z", "vx", "vy", "vz")
        data = np.loadtxt(handle, usecols=[names.index(key) for key in keys], ndmin=2)
    if header[8][:2] != ["ITEM:", "ATOMS"] or len(data) != int(header[3][0]):
        raise ValueError(f"Incomplete kinematic start: {path}")
    atoms = data[:, :7].copy()
    atoms[:, 3] /= (np.pi / 6) * atoms[:, 2]**3
    velocity = np.column_stack((data[:, 0], data[:, 7:10], np.zeros((len(data), 3))))
    result = StringIO()
    result.write(f"Chute kinematic start\n\n{len(data)} atoms\n3 atom types\n\n")
    for axis, (lo, hi) in zip("xyz", bounds, strict=True):
        result.write(f"{lo:.16g} {hi:.16g} {axis}lo {axis}hi\n")
    result.write("\nAtoms # sphere\n\n")
    np.savetxt(result, atoms, fmt="%d %d %.12g %.12g %.12g %.12g %.12g")
    result.write("\nVelocities\n\n")
    np.savetxt(result, velocity, fmt="%d %.12g %.12g %.12g %.12g %.12g %.12g")
    return result.getvalue()


LONG_CHUTE_CASES = [
    dict(case, run=f"extended_{case['run']}", start_from=case,
         settle_steps=0, drive_steps=80_000, sample_every=4_000, snapshots=61,
         write_checkpoint=True)
    for case in CHUTE_CASES
]
LONG_CHUTE_CASES.append(dict(
    run="chute_tan0.6_s853", geometry="incline", seed=853,
    counterflow=True, gravity_m_s2=9.8, tilt_deg=np.degrees(np.arctan(0.60)),
    tan_theta=0.60, packing_cells=(8, 40, 27), initial_chute_speed=0.13,
    settle_steps=0, drive_steps=220_000, sample_every=4_000, snapshots=61,
    monitor_block=20_000, write_checkpoint=True,
))


# Lock the geometry and packing seeds together before any chute model is fitted.
CHUTE_TRAIN_GEOMETRIES = {(32, 23): (881, 907), (32, 29): (919, 937), (48, 23): (953, 971)}
CHUTE_TEST_GEOMETRY = (48, 29)
CHUTE_TEST_SEEDS = (1009, 1031)


def width_depth_chutes(geometries):
    tangent = 0.60
    return [
        dict(run=f"chute_w{width}_h{depth}_s{seed}", geometry="incline",
             seed=seed, counterflow=True, gravity_m_s2=9.8,
             tilt_deg=np.degrees(np.arctan(tangent)), tan_theta=tangent,
             packing_cells=(8, width, depth),
             initial_chute_speed=0.13 * (depth / 27)**1.5,
             settle_steps=0, drive_steps=320_000, sample_every=4_000, snapshots=81,
             monitor_block=20_000, timeout_s=3600)
        for (width, depth), seeds in geometries.items() for seed in seeds
    ]


CHUTE_TRAIN_CASES = width_depth_chutes(CHUTE_TRAIN_GEOMETRIES)
CHUTE_TEST_CASES = width_depth_chutes({CHUTE_TEST_GEOMETRY: CHUTE_TEST_SEEDS})


def long_chute(case):
    case = dict(case)
    source = case.pop("start_from", None)
    if source is not None:
        donor, _, _ = generate_dem(source)
        case["start_dump"] = sorted(ROOT.glob(donor["dumps"]))[-1]
    spec, status, _ = generate_dem(case)
    monitor = (ROOT / spec["dumps"]).parent / "stationarity.txt"
    audit = monitor_stats(monitor, case)
    print(f"{case['run']}: {status}; mean downslope drift {audit['mean_vx_drift']:.1%}", flush=True)
    return spec, audit


def extend_chute_window(case, source):
    """Try one longer averaging window for the same geometry and seed after rewarming."""
    last_dump = sorted(ROOT.glob(source["dumps"]))[-1]
    continuation = dict(case, run=f"{case['run']}_repeat", start_dump=last_dump,
                        settle_steps=0, drive_steps=120_000, snapshots=121, timeout_s=3600)
    return long_chute(continuation)


THIN_CASES = [
    dict(run=f"thin_g1.5_s{seed}", geometry="planar shear", seed=seed,
         gravity_m_s2=1.5, load_pa=100, lid_m_s=0.27, packing_cells=(8, 8, 22),
         settle_steps=20_000, drive_steps=320_000, sample_every=2_000,
         snapshots=51, monitor_block=20_000)
    for seed in MATCHED_SEEDS[:2]
]


def read_planar_windows(case, spec):
    paths = sorted(ROOT.glob(spec["dumps"]))[1:]
    frames = []
    for path in paths:
        _, area, atoms = read_dump(path)
        mobile = atoms[atoms[:, 0] == 1]
        height, inputs, stress, covariance, kinetic = coarse_grain_mobile(
            path, mobile, area, DIAMETER_M, include_fluctuations=True,
        )
        pressure = independent_pressure(height, mobile, area, case)
        frames.append((height, inputs, stress + kinetic, pressure, covariance))
    if len(frames) < DUMPS_PER_WINDOW:
        raise ValueError(f"{case['run']}: too few production snapshots")
    windows = [
        tuple(np.mean(values, axis=0) for values in zip(*frames[i:i + DUMPS_PER_WINDOW]))
        for i in range(0, len(frames) - DUMPS_PER_WINDOW + 1, DUMPS_PER_WINDOW)
    ]
    return dict(zip(("height", "inputs", "stress", "pressure", "covariance"),
                    map(np.stack, zip(*windows)), strict=True))
