"""Shared planar fit and raw-cache development observations for the chute studies."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

import chute_benchmark as cb
import chute_research as research
import dem_chute_data as dem


PLANAR_CASES = [*dem.MATCHED_CASES, *dem.SWEEP_CASES, *dem.THIN_CASES]
DEVELOPMENT_CASES = [
    *(case for case in dem.LONG_CHUTE_CASES if case["tan_theta"] >= 0.55),
    *dem.CHUTE_TRAIN_CASES,
]


def fit_planar(records, *, material_controls=True):
    """Fit from (packing seed, window dictionary) records in study order."""
    records = list(records)

    def join(key):
        return np.concatenate([fields[key] for _, fields in records])

    inputs, pressure = join("inputs"), join("pressure")
    covariance, stress = (join(key)[..., cb.VOIGT] for key in ("covariance", "stress"))
    packing = inputs[..., 0]
    gradient = np.zeros((*packing.shape, 3, 3))
    gradient[..., :, 2] = inputs[..., 1:]
    rate, direction, *_ = cb.tensor_bases(gradient)
    inertia = dem.DIAMETER_M * rate * np.sqrt(dem.SOLID_DENSITY / pressure)
    use = (packing > 0.4) & (rate > 1e-8)
    aligned = np.sum(cb.deviator(stress[use]) * direction[use], axis=(-2, -1)) / (2 * pressure[use])

    def friction(i, parameters):
        mu_s, delta_mu, i0 = parameters
        return mu_s + delta_mu * i / (i0 + i)

    with threadpool_limits(limits=2):
        base = least_squares(lambda params: friction(inertia[use], params) - aligned,
                             x0=(0.25, 0.35, 0.1), bounds=((0., 0., 1e-4), (1.5, 1.5, 3.)),
                             loss="soft_l1", f_scale=0.1)
        if not base.success:
            raise RuntimeError(base.message)
        closures = cb.ChuteClosures(gradient[use], covariance[use], pressure[use], packing[use],
                                    stress[use], dem.DIAMETER_M, dem.SOLID_DENSITY,
                                    lambda i: friction(i, base.x))
        if material_controls:
            seeds = np.concatenate([np.full(len(fields["pressure"]), seed) for seed, fields in records])
            seed_grid = np.broadcast_to(seeds[:, None], pressure.shape)
            research.fit_planar_controls(closures, gradient[use], covariance[use], pressure[use],
                                         stress[use], seed_grid[use])
    return closures


def calibration_from_dumps():
    """Screen raw simulations and prepare only the runs used to fit prospective forecasts."""
    def screen(case):
        runner = dem.run_screened_case if case in dem.MATCHED_CASES else dem.run_benchmark_case
        spec, audit, _ = runner(case)
        return spec, audit["passed"]

    dem.DEM_ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        screened = dict(zip((case["run"] for case in PLANAR_CASES), pool.map(screen, PLANAR_CASES), strict=True))
    windows = []
    for case in PLANAR_CASES:
        spec, passed = screened[case["run"]]
        if case in dem.MATCHED_CASES:
            passed = all(screened[other["run"]][1] for other in dem.MATCHED_CASES
                         if (case["seed"], case["load_pa"]) == (other["seed"], other["load_pa"]))
        if passed:
            windows.append((case["seed"], dem.read_planar_windows(case, spec)))
    closures = fit_planar(windows)

    def observation(case):
        spec, monitor = dem.long_chute(case)

        def measure(spec):
            files = sorted(dem.ROOT.glob(spec["dumps"]))[1:]
            return cb.chute_observation(case, files, dem.DIAMETER_M, dem.SOLID_DENSITY, closures.packing, nz=48)

        obs = measure(spec)
        if case["run"].startswith("chute_w") and not (monitor["passed"] and obs["audit"]["map_passed"]):
            spec, monitor = dem.extend_chute_window(case, spec)
            obs = measure(spec)
        return obs, bool(monitor["passed"] and obs["audit"]["map_passed"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        observations = list(pool.map(observation, DEVELOPMENT_CASES))
    return closures, observations
