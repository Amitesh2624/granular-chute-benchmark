"""Run frozen forward predictions, blind DEM scoring, and the signed-force pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import chute_calibration as calibration_data
import chute_benchmark as cb
import chute_research as research
import dem_chute_data as dem

OUTPUT = PROJECT / "chute_prospective"
PROTOCOL = OUTPUT / "protocol.json"
CONFIG = json.loads(PROTOCOL.read_text())
REFIT, TENSOR = research.AXIAL_ANCHORS
HYBRID = "Refit axial + tensor stress and viscosity"
CORRECTIONS = {"Refit + solver fit": REFIT, "Tensor + solver fit": TENSOR}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    def numpy_scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")
    temporary.write_text(json.dumps(data, indent=2, default=numpy_scalar) + "\n")
    temporary.replace(path)


def read_cases(rows, prefix, timing, checkpoint=True):
    cases = dem.width_depth_chutes({(row["width"], row["depth"]): row["seeds"] for row in rows})
    return [dict(case, run=prefix + case["run"], tan_theta=CONFIG["tan_theta"],
                 tilt_deg=float(np.degrees(np.arctan(CONFIG["tan_theta"]))),
                 drive_steps=timing["warmup"], sample_every=timing["sample_every"],
                 snapshots=timing["snapshots"], write_checkpoint=checkpoint,
                 timeout_s=14400) for case in cases]


def calibration():
    """Fit the locked model roster from planar and development simulations."""
    closures, observations = calibration_data.calibration_from_dumps()
    cases = calibration_data.DEVELOPMENT_CASES
    weights = {}
    with threadpool_limits(limits=2):
        for name, anchor in CORRECTIONS.items():
            records = []
            for case, (obs, accepted) in zip(cases, observations, strict=True):
                if accepted:
                    flow = cb.solve_chute(anchor, closures, *obs["solver_args"])
                    if flow["converged"]:
                        # A zero stress weight gives the same velocity fit for total stress or remainder.
                        records.append((case["packing_cells"][1:], obs, flow))
            weights[name], _, fit = cb.fit_solver_correction(records, closures, objectives=((1., 0.),))
            print(name, fit["alpha"], weights[name], flush=True)
    return closures, weights


def geometry_args(case, packing):
    """Use only the prescribed initial packing and material properties."""
    data = dem.make_packing(case)
    extent = {line.split()[-2]: tuple(map(float, line.split()[:2]))
              for line in data.splitlines() if line.endswith(("xlo xhi", "ylo yhi"))}
    atoms = np.loadtxt(data.split("Atoms # sphere")[1].split("Velocities")[0].splitlines())
    width = extent["ylo"][1] - extent["ylo"][0]
    length = extent["xlo"][1] - extent["xlo"][0]
    height = np.pi / 6 * np.sum(atoms[atoms[:, 1] == 1, 2]**3) / (width * length * packing)
    ny = 4 * round(48 * case["packing_cells"][1] / (4 * 40))
    return (width, height, 3.5 * dem.DIAMETER_M, case["tan_theta"], case["gravity_m_s2"],
            ny, CONFIG["grid_depth"])


def all_models(args, closures, weights):
    base_names = [name for name in CONFIG["models"] if name not in {*CORRECTIONS, HYBRID, "Zero transverse"}]
    flows = {name: cb.solve_chute(name, closures, *args) for name in base_names}
    for name, parent in CORRECTIONS.items():
        flows[name] = cb.apply_solver_correction(flows[parent], closures, weights[name])
    flows[HYBRID] = next(flow for stress, eta, flow in research.crossed_chute_flows(flows[REFIT], closures)
                         if stress == eta == TENSOR)
    zero = flows[REFIT]["velocity"].copy()
    zero[..., 1:] = 0
    flows["Zero transverse"] = dict(flows[REFIT], velocity=zero)
    return flows


def hash_file(path):
    with path.open("rb") as handle:
        digest = sha256()
        while chunk := handle.read(1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(closures, weights, cases):
    manifest = OUTPUT / "blind_manifest.json"
    if manifest.exists():
        read_lock(cases)
        return
    directory = OUTPUT / "predictions"
    directory.mkdir(exist_ok=True)
    hashes = {}
    with threadpool_limits(limits=2):
        for case in cases:
            args = geometry_args(case, closures.packing)
            flows = all_models(args, closures, weights)
            path = directory / f'{case["run"]}.npz'
            model_names = CONFIG["models"]
            np.savez_compressed(path, packing=closures.packing, args=args, models=model_names,
                                y=flows[REFIT]["y"], z=flows[REFIT]["z"],
                                velocity=np.stack([flows[m]["velocity"] for m in model_names]),
                                stress=np.stack([flows[m]["stress"] for m in model_names]),
                                converged=[flows[m]["converged"] for m in model_names],
                                momentum_residual=[flows[m]["momentum_residual"] for m in model_names],
                                divergence=[flows[m]["divergence"] for m in model_names])
            hashes[path.name] = hash_file(path)
            print("Frozen predictions", case["run"], flush=True)
    from datetime import datetime, timezone
    code_files = ["chute_benchmark.py", "chute_research.py", "dem_chute_data.py",
                  "chute_calibration.py", "chute_prospective/run.py"]
    write_json(manifest, dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
                             protocol_sha256=hash_file(PROTOCOL), prediction_sha256=hashes,
                             code_sha256={name: hash_file(PROJECT / name) for name in code_files},
                             packing=closures.packing,
                             solver_weights={name: value.tolist() for name, value in weights.items()}))


def read_lock(cases):
    lock = json.loads((OUTPUT / "blind_manifest.json").read_text())
    if hash_file(PROTOCOL) != lock["protocol_sha256"]:
        raise ValueError("Blind protocol changed after freeze.")
    for case in cases:
        path = OUTPUT / "predictions" / f'{case["run"]}.npz'
        if hash_file(path) != lock["prediction_sha256"][path.name]:
            raise ValueError(f"Frozen prediction changed: {path.name}")
    return lock


def observe(case, specification, packing):
    files = sorted(dem.ROOT.glob(specification["dumps"]))[1:]
    return cb.chute_observation(case, files, dem.DIAMETER_M, dem.SOLID_DENSITY,
                                packing, nz=CONFIG["grid_depth"])


def restart_path(spec):
    return str((dem.ROOT / spec["dumps"]).parent.resolve() / "final.restart")


def score_blind(case, packing):
    attempts = []
    spec, monitor = dem.long_chute(case)
    obs = observe(case, spec, packing)
    attempts.append(dict(run=case["run"], attempt=1, **monitor, **obs["audit"]))
    if not (monitor["passed"] and obs["audit"]["map_passed"]):
        timing = CONFIG["uniform_extension"]
        extension = dict(case, run=case["run"] + "_extension", start_restart=restart_path(spec),
                         drive_steps=timing["warmup"], sample_every=timing["sample_every"],
                         snapshots=timing["snapshots"])
        spec, monitor = dem.long_chute(extension)
        obs = observe(extension, spec, packing)
        attempts.append(dict(run=case["run"], attempt=2, **monitor, **obs["audit"]))
    eligible = monitor["passed"] and obs["audit"]["map_passed"]
    scale = np.sqrt(dem.DIAMETER_M * case["gravity_m_s2"] / np.hypot(1, case["tan_theta"]))
    scores = []
    with np.load(OUTPUT / "predictions" / f'{case["run"]}.npz') as frozen:
        np.testing.assert_allclose(frozen["args"], obs["solver_args"], rtol=2e-6, atol=1e-10)
        for i, model in enumerate(frozen["models"]):
            flow = {key: frozen[key][i] for key in ("velocity", "stress", "converged",
                                                      "momentum_residual", "divergence")}
            score = cb.score_chute(flow, obs)
            blocks = score.pop("block_rmse")
            scores.append(dict(run=case["run"], geometry=f"{case['packing_cells'][1]}×{case['packing_cells'][2]}",
                               seed=case["seed"], eligible=eligible, model=model,
                               transverse_dimensionless=score["transverse_mm_s"] / (1000 * scale),
                               block_min_mm_s=float(blocks.min()), block_max_mm_s=float(blocks.max()), **score))
    return dict(attempts=attempts, scores=scores)


def execute_blind(cases, jobs):
    lock = read_lock(cases)
    def run(case):
        try:
            result = score_blind(case, lock["packing"])
        except (ValueError, RuntimeError, OSError, AssertionError) as exc:
            result = dict(error=str(exc), attempts=[], scores=[])
        write_json(OUTPUT / f'{case["run"]}_scores.json', result)
        return result
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        results = list(executor.map(run, cases))
    scores = pd.DataFrame([row for result in results for row in result["scores"]])
    pd.DataFrame([row for result in results for row in result["attempts"]]).to_csv(
        OUTPUT / "blind_attempts.csv", index=False)
    failures = {case["run"]: result["error"] for case, result in zip(cases, results) if "error" in result}
    write_json(OUTPUT / "blind_failures.json", failures)
    if scores.empty:
        raise RuntimeError("No blind trajectories were scored.")
    scores.to_csv(OUTPUT / "blind_scores.csv", index=False)
    summaries = []
    for label, subset in (("all scored", scores), ("stationary", scores[scores.eligible])):
        if subset.empty:
            continue
        metrics = ["transverse_dimensionless", "transverse_mm_s", "downstream_mm_s"]
        grouped = subset.groupby(["model", "geometry"])[metrics].mean()
        summary = grouped.groupby("model").mean().sort_values("transverse_dimensionless")
        summary["geometries"] = grouped.groupby("model").size()
        summary["runs"] = subset.groupby("model").size()
        summary["converged"] = subset.groupby("model").converged.sum()
        summaries.append(summary.reset_index().assign(panel=label))
    pd.concat(summaries).to_csv(OUTPUT / "blind_summary.csv", index=False)
    print(pd.concat(summaries).to_string(index=False), flush=True)
    if failures:
        raise RuntimeError(f"Blind trajectories with errors: {list(failures)}")


def probe_response(flow, model, closures, args, envelope, tangent=False):
    """Return velocity per unit amplitude from the discrete weak momentum balance."""
    width, height, floor, slope, gravity, ny, nz = args
    dy, dz = width / ny, height / nz
    dy_op, dz_op, active, mixed, shear = cb.transverse_operators(ny, nz, dy, dz)
    grad_y = dz_op[:, active]
    grad_z = -dy_op[:, active]
    visc = sparse.diags(flow["viscosity"].ravel())
    scalar = 4 * mixed.T @ visc @ mixed + shear.T @ visc @ shear
    rhs = grad_y.T @ (closures.packing * closures.solid_density
                     * gravity / np.hypot(1, slope) * envelope.ravel())
    matrix = scalar
    if tangent:
        indices = np.arange(ny * nz)
        right = sparse.csr_matrix((np.ones(len(indices)), (indices, (indices + nz) % len(indices))),
                                  shape=(len(indices), len(indices)))
        dyy = ((right + right.T - 2 * sparse.eye(len(indices))) / dy**2)[:, active]
        dzz = shear + dyy
        gradient = cb.cross_gradient(flow["velocity"] * [1., 0., 0.], dy, dz)
        pressure = flow["pressure"]
        packing = np.full_like(pressure, closures.packing)

        def constitutive(gradient):
            stress, _ = closures.evaluate(model, gradient, pressure, packing,
                                          rate_floor=cb.CHUTE_RATE_FLOOR)
            return np.stack((stress[..., 1, 1] - stress[..., 2, 2], stress[..., 1, 2]), axis=-1)

        increment = 1e-3
        directions = np.zeros((3, 3, 3))
        directions[0, 1, 1] = 1.
        directions[0, 2, 2] = -1.
        directions[1, 1, 2] = 1.
        directions[2, 2, 1] = 1.
        matrix = sparse.csr_matrix(scalar.shape)
        for perturbation, op in zip(directions, (mixed, dzz, -dyy), strict=True):
            tangent_stress = (constitutive(gradient + increment * perturbation)
                              - constitutive(gradient - increment * perturbation)) / (2 * increment)
            normal, transverse = tangent_stress.reshape(-1, 2).T
            matrix += mixed.T @ sparse.diags(normal) @ op + shear.T @ sparse.diags(transverse) @ op

    response = splu(matrix.tocsc()).solve(rhs)
    symmetric = (matrix + matrix.T) * 0.5
    scale = 1 / np.sqrt(scalar.diagonal())
    scaled = sparse.diags(scale) @ symmetric @ sparse.diags(scale)
    from scipy.sparse.linalg import eigsh, ArpackNoConvergence
    try:
        minimum = float(eigsh(scaled, k=1, which="SA", return_eigenvectors=False,
                              tol=5e-4, maxiter=2500)[0])
    except ArpackNoConvergence:
        minimum = None
    velocity = np.stack((grad_y @ response, grad_z @ response), axis=-1).reshape(ny, nz, 2)
    return velocity, minimum, float(np.linalg.norm(matrix @ response-rhs)/np.linalg.norm(rhs))


def make_probe_predictions(case, closures):
    args = geometry_args(case, closures.packing)
    width, height, floor, _, _, _, _ = args
    base = cb.solve_chute(REFIT, closures, *args)
    hybrid = next(flow for stress, eta, flow in research.crossed_chute_flows(base, closures)
                  if stress == eta == TENSOR)
    y, z = base["y"], base["z"]
    yy, zz = np.meshgrid(y, z, indexing="ij")
    envelope = np.sin(2 * np.pi * yy / width) * np.sin(np.pi * (zz - floor) / height)**2
    results = {}
    for label, flow, model, tangent in (
        ("refit scalar", base, REFIT, False), ("tensor scalar", hybrid, TENSOR, False),
        ("refit tangent", base, REFIT, True), ("tensor tangent", hybrid, TENSOR, True),
    ):
        velocity, minimum, residual = probe_response(flow, model, closures, args, envelope, tangent)
        results[label] = dict(response=velocity, symmetric_min=minimum, relative_residual=residual)
    np.savez_compressed(OUTPUT / f'probe_predictions_{case["seed"]}.npz',
                        **{key: value["response"] for key, value in results.items()})
    return args, results


def probe_arm(parent, spec, amplitude, args, packing):
    timing = CONFIG["probe"]["branch_steps"]
    _, height, floor, *_ = args
    label = f'{amplitude:+.3f}'.replace("+", "p").replace("-", "m").replace(".", "")
    branch = dict(parent, run=parent["run"].replace("parent", "branch") + "_" + label,
                  start_restart=restart_path(spec), probe_amplitude=amplitude,
                  probe_floor=floor, probe_height=height, write_checkpoint=False,
                  drive_steps=timing["warmup"], sample_every=timing["sample_every"],
                  snapshots=timing["snapshots"])
    spec, monitor = dem.long_chute(branch)
    obs = observe(branch, spec, packing)
    path = (dem.ROOT / spec["dumps"]).parent
    log = (path / "log.lammps").read_text()
    load = np.loadtxt(path / "probe_load.txt", ndmin=2)
    load = load[load[:, 0] >= timing["warmup"], 1]
    audit = dict(**monitor, **obs["audit"], load_mean_N=float(np.mean(load)),
                 load_rms_N=float(np.sqrt(np.mean(load**2))),
                 restores_neighbor_history="fix ID: NEIGH_HISTORY" in log)
    return obs, audit


def paired_probe(plus, minus, zero, amplitude, predictions):
    obs_p, obs_m, obs_0 = plus[0], minus[0], zero[0]
    obs = dict(obs_0, mask=obs_0["mask"] & obs_p["mask"] & obs_m["mask"])
    response = (obs_p["velocity"] - obs_m["velocity"]) / (2 * amplitude)
    block_response = (obs_p["blocks"] - obs_m["blocks"]) / (2 * amplitude)
    gain = cb.chute_circulation(response, obs)
    block_gain = cb.chute_circulation(block_response, obs)
    standard_error = block_gain.std(axis=0, ddof=1) / np.sqrt(len(block_gain))
    nonlinear = (obs_p["velocity"] + obs_m["velocity"]) / 2 - obs_0["velocity"]
    scores = []
    for label, pred in predictions.items():
        model_velocity = np.zeros_like(response)
        model_velocity[..., 1:] = pred["response"]
        model_gain = cb.chute_circulation(model_velocity, obs)
        scores.append(dict(model=label, mm_s_per_amplitude=1000 * cb.vector_rms(
            (response - model_velocity)[obs["mask"], 1:]), left=model_gain[0], right=model_gain[1],
            symmetric_min=pred["symmetric_min"], relative_residual=pred["relative_residual"]))
    result = dict(amplitude=amplitude, gain=gain.tolist(), block_gain=block_gain.tolist(),
                  block_standard_error=standard_error.tolist(),
                  odd_response_mm_s=1000 * amplitude * cb.vector_rms(response[obs["mask"], 1:]),
                  even_response_mm_s=1000 * cb.vector_rms(nonlinear[obs["mask"], 1:]),
                  axial_odd_mm_s=1000 * amplitude * float(np.sqrt(np.mean(response[obs["mask"], 0]**2))),
                  packing_rms_change=float(np.sqrt(np.mean(
                      (obs_p["packing"][obs["mask"]] - obs_m["packing"][obs["mask"]])**2))),
                  scores=scores)
    return result


def execute_probe(closures, weights, jobs):
    del weights
    cfg = CONFIG["probe"]
    cases = read_cases(cfg["parents"], "probe_parent_", cfg["parent_steps"])
    jobs_by_seed = {}
    with threadpool_limits(limits=2):
        for case in cases:
            jobs_by_seed[case["seed"]] = make_probe_predictions(case, closures)
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        parents = {case["seed"]: executor.submit(dem.long_chute, case) for case in cases}
        def branches(case, amplitudes):
            args, predicted = jobs_by_seed[case["seed"]]
            spec, monitor = parents[case["seed"]].result()
            parent_obs = observe(case, spec, closures.packing)
            return case, predicted, parent_obs, monitor, {
                amp: executor.submit(probe_arm, case, spec, amp, args, closures.packing)
                for amp in amplitudes}
        def collect(item):
            case, predicted, parent_obs, parent_monitor, queued = item
            results = {amp: future.result() for amp, future in queued.items()}
            zero = results[0.]
            support = zero[0]["mask"] & parent_obs["mask"]
            result = dict(seed=case["seed"], geometry=case["packing_cells"][1:],
                          parent=dict(**parent_monitor, **parent_obs["audit"]),
                          restart_zero_difference_mm_s=1000 * cb.vector_rms(
                              (zero[0]["velocity"]-parent_obs["velocity"])[support, 1:]),
                          arms={str(amp): result[1] for amp, result in results.items()},
                          outcomes=[paired_probe(results[amp], results[-amp], zero, amp, predicted)
                                    for amp in queued if amp > 0])
            write_json(OUTPUT / f'probe_seed_{case["seed"]}.json', result)
            return result
        tuning_case = next(case for case in cases if case["seed"] == cfg["tuning_seed"])
        full, half = cfg["amplitude"], cfg["half_amplitude"]
        tuning = collect(branches(tuning_case, (0., full, -full, half, -half)))
        full_result, half_result = tuning["outcomes"]
        difference = np.array(full_result["block_gain"]) - np.array(half_result["block_gain"])
        delta_se = difference.std(axis=0, ddof=1) / np.sqrt(len(difference))
        agrees = np.all(np.abs(difference.mean(axis=0)) <= 2 * delta_se)
        resolved = np.all(np.abs(half_result["gain"]) > 2 * np.array(half_result["block_standard_error"]))
        choose = half if agrees and resolved else full
        write_json(OUTPUT / "probe_amplitude.json", dict(chosen=choose, half_agrees=bool(agrees),
                                                        half_resolved=bool(resolved),
                                                        tuning_seed=tuning_case["seed"]))
        print("Tuning complete", choose, "linear screen", bool(agrees and resolved), flush=True)
        pending = [branches(case, (0., choose, -choose)) for case in cases if case != tuning_case]
        all_results = [tuning, *[collect(item) for item in pending]]
    summary = [dict(seed=result["seed"], geometry="×".join(map(str, result["geometry"])),
                    amplitude=outcome["amplitude"], odd_mm_s=outcome["odd_response_mm_s"],
                    even_mm_s=outcome["even_response_mm_s"], **score)
               for result in all_results for outcome in result["outcomes"] for score in outcome["scores"]]
    pd.DataFrame(summary).to_csv(OUTPUT / "probe_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "blind", "probe"))
    parser.add_argument("--jobs", type=int, default=4)
    options = parser.parse_args()
    cases = read_cases(CONFIG["blind"], "blind_", CONFIG["blind_steps"])
    if options.stage == "blind":
        execute_blind(cases, options.jobs)
    elif options.stage == "freeze":
        if (OUTPUT / "blind_manifest.json").exists():
            read_lock(cases)
        else:
            freeze(*calibration(), cases)
    else:
        execute_probe(*calibration(), options.jobs)


if __name__ == "__main__":
    main()
