"""Matched planar calibration and development-only chute diagnostics."""

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_erosion
from scipy.sparse.linalg import lsmr

import chute_benchmark as cb


def fit_planar_controls(closures, gradient, covariance, pressure, stress, seeds):
    """Give each planar packing equal weight and use the same ridge grid for both designs."""
    rate, *bases = cb.tensor_bases(gradient)
    inertia = closures.diameter * rate * np.sqrt(closures.solid_density / pressure)
    theta = closures.solid_density * cb.transverse_temperature(covariance, cb.STREAMWISE) / pressure
    tensor = cb.tensor_design(bases, covariance, inertia)
    directions = np.stack((bases[0], -bases[1], -bases[2]), axis=-1)
    law = np.einsum("...ijk,...kl->...ijl", directions, cb.published_mu_design(inertia, theta))
    published = law @ cb.PUBLISHED_COEFFICIENTS
    target = cb.deviator(stress) / pressure[..., None, None]
    groups = [seeds == seed for seed in np.unique(seeds)]
    if len(groups) < 2:
        raise ValueError("Planar calibration requires multiple independent packings.")

    def statistics(design, residual, mask):
        x = design[mask].reshape(-1, design.shape[-1])
        y = residual[mask].ravel()
        return x.T @ x / len(y), x.T @ y / len(y), np.mean(y**2)

    def fit(design, residual, conditional=False):
        moments = [statistics(design, residual, mask) for mask in groups]

        def solve(entries, alpha):
            xx, xy, _ = [np.mean(values, axis=0) for values in zip(*entries)]
            return np.linalg.solve(xx + alpha * np.eye(len(xy)), xy)

        scores = []
        for alpha in (0.0001, 0.001, 0.01, 0.1):
            errors = []
            for index, (xx, xy, yy) in enumerate(moments):
                entries = moments[:index] + moments[index + 1:]
                if conditional:
                    fold_delta = solve(law_moments[:index] + law_moments[index + 1:], refit_alpha)
                    adjusted = target - published - law @ fold_delta
                    entries = [statistics(design, adjusted, mask) for mask in groups]
                    xx, xy, yy = entries.pop(index)
                weights = solve(entries, alpha)
                errors.append(weights @ xx @ weights - 2 * weights @ xy + yy)
            scores.append((np.sqrt(max(np.mean(errors), 0)), alpha))
        rmse, alpha = min(scores)
        return solve(moments, alpha), dict(alpha=alpha, cv_rmse=rmse)

    delta, refit = fit(law, target - published)
    closures.refit_coefficients = cb.PUBLISHED_COEFFICIENTS + delta
    refitted = law @ closures.refit_coefficients
    matched, original = fit(tensor, target - published)
    # Refit the base inside every fold when selecting the increment on top of it.
    law_moments = [statistics(law, target - published, mask) for mask in groups]
    refit_alpha = refit["alpha"]
    increment, joint = fit(tensor, target - refitted, conditional=True)
    closures.matched_residuals = {"Matched tensor": matched, "Refitted + tensor": increment}
    trace_pressure = -np.trace(stress, axis1=-2, axis2=-1) / 3
    return dict(refit=refit, matched=original, refit_plus_tensor=joint,
                raw_law_condition=float(np.linalg.cond(law.reshape(-1, law.shape[-1]))),
                trace_pressure_relative_rms=float(np.sqrt(np.mean((trace_pressure / pressure - 1)**2))))


def cross_plane_audit(base, alternate, observation, closures, alternate_model):
    """Compare force contributions and reconstruct measured stress with the benchmark stencil."""
    eta = base["viscosity"]
    shape = eta.shape
    dy, dz = np.diff(base["y"][:2])[0], np.diff(base["z"][:2])[0]
    dy_op, dz_op, active, mixed, shear = cb.transverse_operators(*shape, dy, dz)
    velocity_op = sparse.vstack((dz_op[:, active], -dy_op[:, active])).tocsr()
    mask = observation["mask"]
    interior = binary_erosion(mask, iterations=2).ravel()[active]
    if not interior.any():
        raise ValueError("No compact interior test functions fit within the scoring mask.")

    def force(stress):
        normal, twice_shear = cb.cross_plane_components(stress).reshape(-1, 2).T
        return mixed.T @ normal - shear.T @ (0.5 * twice_shear)

    remainder = []
    reconstruction = []
    for velocity, stress in zip(
        [observation["velocity"], *observation["blocks"]],
        [observation["stress"], *observation["stress_blocks"]], strict=True,
    ):
        transverse = velocity[..., 1:]
        stream = lsmr(velocity_op, transverse.transpose(2, 0, 1).ravel(),
                      atol=1e-9, btol=1e-9, maxiter=8 * velocity_op.shape[1])[0]
        projected = (velocity_op @ stream).reshape(2, *shape).transpose(1, 2, 0)
        viscous = np.zeros_like(stress)
        viscous[..., 1, 1] = (2 * eta.ravel() * (mixed @ stream)).reshape(shape)
        viscous[..., 2, 2] = -viscous[..., 1, 1]
        viscous[..., 1, 2] = viscous[..., 2, 1] = (eta.ravel() * (shear @ stream)).reshape(shape)
        rest = stress - viscous
        remainder.append(rest)
        predicted, _ = cb.transverse_velocity(eta, rest, dy, dz)
        reconstruction.append(dict(
            projection_mm_s=1000 * cb.vector_rms((projected - transverse)[mask]),
            oracle_mm_s=1000 * cb.vector_rms((predicted - transverse)[mask]),
            interior_closure_load_ratio=np.linalg.norm((force(rest) - force(base["stress"]))[interior])
            / max(np.linalg.norm(force(rest)[interior]), 1e-12),
            interior_momentum_residual_ratio=np.linalg.norm(force(stress)[interior])
            / max(np.linalg.norm(force(viscous)[interior]), 1e-12),
        ))

    axial = np.zeros_like(base["velocity"])
    axial[..., 0] = base["velocity"][..., 0]
    pressure = base["pressure"]
    matched_stress, _ = closures.evaluate(
        alternate_model, cb.cross_gradient(axial, dy, dz), pressure,
        np.full_like(pressure, closures.packing), rate_floor=cb.CHUTE_RATE_FLOOR,
    )
    delta = matched_stress - base["stress"]
    normal = np.zeros_like(delta)
    normal[..., 1, 1] = delta[..., 1, 1]
    normal[..., 2, 2] = delta[..., 2, 2]
    shear_only = np.zeros_like(delta)
    shear_only[..., 1, 2] = shear_only[..., 2, 1] = delta[..., 1, 2]
    swaps = {"base": (eta, base["stress"]),
             "normal": (eta, base["stress"] + normal),
             "shear": (eta, base["stress"] + shear_only),
             "both": (eta, matched_stress),
             "viscosity": (alternate["viscosity"], base["stress"])}
    scores = {}
    observed = observation["velocity"][mask, 1:]
    for name, (viscosity, stress) in swaps.items():
        predicted, _ = cb.transverse_velocity(viscosity, stress, dy, dz)
        scores[name] = 1000 * cb.vector_rms(predicted[mask] - observed)
    scores["normal_force_rms"] = np.sqrt(np.mean(force(normal)[interior]**2))
    scores["shear_force_rms"] = np.sqrt(np.mean(force(shear_only)[interior]**2))
    scores["combined_force_rms"] = np.sqrt(np.mean(force(normal + shear_only)[interior]**2))
    design = cb.cross_plane_stress_terms(base, closures)
    responses, _ = cb.transverse_responses(eta, design, dy, dz)
    singular_values = np.linalg.svd(responses[mask].reshape(-1, design.shape[-1]), compute_uv=False)
    scores["response_rank"] = int(np.sum(singular_values > 1e-3 * singular_values[0]))
    return reconstruction, scores, remainder[0]


AXIAL_ANCHORS = ("Refitted Kim–Kamrin", "Tensor correction")


def crossed_chute_flows(anchor, closures, anchors=AXIAL_ANCHORS):
    """Change transverse stress and viscosity independently on one fixed axial field."""
    dy, dz = np.diff(anchor["y"])[0], np.diff(anchor["z"])[0]
    states = {model: cb.axial_stress_and_viscosity(
        model, closures, anchor["velocity"][..., 0], anchor["pressure"], dy, dz,
    ) for model in anchors}
    for resistance, (_, viscosity, clipped) in states.items():
        stress_fields = np.stack([state[0] for state in states.values()], axis=-1)
        responses, divergence = cb.transverse_responses(viscosity, stress_fields, dy, dz)
        for index, (source, (stress, _, _)) in enumerate(states.items()):
            velocity = anchor["velocity"].copy()
            velocity[..., 1:] = responses[..., index]
            yield source, resistance, dict(
                anchor, velocity=velocity, stress=stress, viscosity=viscosity,
                divergence=float(divergence[index]), clipped_fraction=float(clipped.mean()),
            )


def normal_and_shear_loop_changes(base, alternate, observation):
    """Apply each stress perturbation through the same solver and signed loop functional."""
    dy, dz = np.diff(base["y"])[0], np.diff(base["z"])[0]
    delta = alternate["stress"] - base["stress"]
    parts = np.zeros((*delta.shape, 2))
    parts[..., 1, 1, 0] = delta[..., 1, 1]
    parts[..., 2, 2, 0] = delta[..., 2, 2]
    parts[..., 1, 2, 1] = parts[..., 2, 1, 1] = delta[..., 1, 2]
    response, _ = cb.transverse_responses(base["viscosity"], parts, dy, dz)
    velocity = np.zeros((2, *base["velocity"].shape))
    velocity[..., 1:] = np.moveaxis(response, -1, 0)
    contributions = cb.chute_circulation(velocity, observation)
    np.testing.assert_allclose(contributions.sum(axis=0), cb.chute_circulation(
        alternate["velocity"] - base["velocity"], observation,
    ), atol=1e-12)
    return contributions


def projection_trials(observation, bulk_packing, gap_blocks):
    """Fit the velocity or mass-flux streamfunction on one DEM window and score both."""
    mask = observation["mask"]
    shape = mask.shape
    dy, dz = np.diff(observation["y"])[0], np.diff(observation["z"])[0]
    dy_op, dz_op, active, _, _ = cb.transverse_operators(*shape, dy, dz)
    operator = sparse.vstack((dz_op[:, active], -dy_op[:, active])).tocsr()
    use = np.tile(mask.ravel(), 2)
    moments = observation["block_moments"]
    counts = observation["block_counts"]
    count = (len(counts) - gap_blocks) // 2
    if count < 2:
        raise ValueError("A projection window needs at least two blocks.")

    def window(selection):
        data = moments[selection].sum(axis=0) / counts[selection].sum()
        phi = data[..., 0]
        momentum = data[..., 2:4]
        velocity = np.divide(momentum, phi[..., None], out=np.zeros_like(momentum),
                             where=phi[..., None] > 0)
        return phi, velocity

    early = window(slice(count))
    late = window(slice(-count, None))
    for direction, (train, test) in enumerate(((early, late), (late, early))):
        packing, velocity = train
        for label, phi, support in (
            ("Whole-grid velocity", np.ones(shape), np.ones_like(use)),
            ("Dense-mask velocity", np.ones(shape), use),
            ("Dense-mask mass flux, observed packing", packing, use),
            ("Dense-mask mass flux, constant predicted packing", np.full(shape, bulk_packing), use),
        ):
            phi_vector = np.tile(phi.ravel(), 2)
            target = velocity.transpose(2, 0, 1).ravel()
            design = operator[support].multiply((1 / phi_vector[support])[:, None]).tocsr()
            result = lsmr(design, target[support], atol=1e-8, btol=1e-8, maxiter=8 * design.shape[1])
            projected = design @ result[0]
            fitted = projected[use] if support.all() else projected
            held = test[1].transpose(2, 0, 1).ravel()[use]
            yield dict(direction=direction, method=label, gap_blocks=gap_blocks,
                       same_mm_s=1000 * cb.vector_rms((fitted - target[use]).reshape(2, -1).T),
                       held_mm_s=1000 * cb.vector_rms((fitted - held).reshape(2, -1).T),
                       lsmr_status=result[1])
        yield dict(direction=direction, method="Raw window", gap_blocks=gap_blocks,
                   same_mm_s=0., held_mm_s=1000 * cb.vector_rms((velocity - test[1])[mask]),
                   lsmr_status=0)


def rank_correction_trials(records):
    """Compare nested geometry-held-out velocity fits in pooled response directions."""
    ranks = (0, 1, 2, 4)
    penalties = (1e-4, 1e-3, 1e-2, 1e-1, 1.)
    geometries = sorted({record["geometry"] for record in records})

    def moments(subset):
        def case_moments(record):
            x = record["response"].reshape(-1, 4) / record["scale"]
            y = record["target"].ravel() / record["scale"]
            return x.T @ x / len(y), x.T @ y / len(y)

        groups = []
        for geometry in sorted({r["geometry"] for r in subset}):
            group = [case_moments(r) for r in subset if r["geometry"] == geometry]
            groups.append([np.mean(values, axis=0) for values in zip(*group)])
        return [np.mean(values, axis=0) for values in zip(*groups)]

    def basis(subset):
        gram, rhs = moments(subset)
        eigenvalues, vectors = np.linalg.eigh(gram)
        return np.maximum(eigenvalues[::-1], 0), vectors[:, ::-1], rhs

    def fit(decomposition, rank, alpha):
        eigenvalues, vectors, rhs = decomposition
        v = vectors[:, :rank]
        return v @ ((v.T @ rhs) / (eigenvalues[:rank] + alpha))

    def error(record, coefficients):
        return cb.vector_rms(record["response"] @ coefficients - record["target"])

    for geometry in geometries:
        training = [r for r in records if r["geometry"] != geometry]
        held = [r for r in records if r["geometry"] == geometry]
        pooled = basis(training)
        inner = []
        for validation_geometry in sorted({r["geometry"] for r in training}):
            fold = [r for r in training if r["geometry"] != validation_geometry]
            inner.append((basis(fold), [r for r in training if r["geometry"] == validation_geometry]))
        angles = [np.degrees(np.arccos(np.clip(np.linalg.svd(
            pooled[1][:, :2].T @ basis([r])[1][:, :2], compute_uv=False,
        )[-1], 0, 1))) for r in held]
        for rank in ranks:
            def validation_error(alpha):
                return np.mean([np.mean([error(r, fit(decomp, rank, alpha)) / r["scale"]
                                        for r in validation]) for decomp, validation in inner])

            alpha = min(penalties, key=validation_error) if rank else 0.
            coefficients = fit(pooled, rank, alpha)
            for record, angle in zip(held, angles, strict=True):
                yield dict(geometry=geometry, run=record["run"], rank=rank, alpha=alpha,
                           mm_s=1000 * error(record, coefficients),
                           scaled=error(record, coefficients) / record["scale"],
                           angle_deg=angle)


def correction_record(run, geometry, flow, observation, closures):
    """Build scaled training records without using observed fields as predictors."""
    dy, dz = np.diff(flow["y"])[0], np.diff(flow["z"])[0]
    terms = cb.cross_plane_stress_terms(flow, closures)
    responses, _ = cb.transverse_responses(flow["viscosity"], terms, dy, dz)
    mask = observation["mask"]
    _, _, _, slope, gravity, *_ = observation["solver_args"]
    return dict(run=run, geometry=geometry, response=responses[mask],
                scale=np.sqrt(gravity * closures.diameter / np.hypot(1, slope)),
                target=(observation["velocity"] - flow["velocity"])[mask, 1:])


def window_response_ceiling(flow, observation, closures, gap_blocks=2):
    """Fit free coefficients on one window and score the other as a diagnostic."""
    mask = observation["mask"]
    dy, dz = np.diff(flow["y"])[0], np.diff(flow["z"])[0]
    terms = cb.cross_plane_stress_terms(flow, closures)
    response, _ = cb.transverse_responses(flow["viscosity"], terms, dy, dz)
    design = response[mask].reshape(-1, terms.shape[-1])
    moments = observation["block_moments"]
    count = (len(moments) - gap_blocks) // 2

    def residual(window):
        summed = moments[window].sum(axis=0)[mask]
        return (summed[:, 2:4] / summed[:, :1] - flow["velocity"][mask, 1:]).ravel()

    early, late = (residual(window) for window in (slice(count), slice(-count, None)))
    for train, held in ((early, late), (late, early)):
        coefficients, _, rank, _ = np.linalg.lstsq(design, train, rcond=1e-3)
        residuals = (train, design @ coefficients - train, held, design @ coefficients - held)
        yield dict(rank=rank, **{key: 1000 * cb.vector_rms(values.reshape(-1, 2))
                                for key, values in zip(("train_base", "train_fit", "held_base", "held_fit"),
                                                       residuals, strict=True)})


def reflection_residual(observation):
    """Measure the part of the raw DEM mean that violates left-right parity."""
    velocity = observation["velocity"][..., 1:]
    mirrored = velocity[::-1] * [-1, 1]
    common = observation["mask"] & observation["mask"][::-1]
    return 1000 * cb.vector_rms((0.5 * (velocity - mirrored))[common])
