"""Cross-section fields, tensor closures, and a reduced steady chute solver."""

import gzip

import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.optimize import NoConvergence, newton_krylov
from scipy.sparse.linalg import splu, spsolve
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


VOIGT = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
IDENTITY = np.eye(3)
STREAMWISE = np.array([1.0, 0.0, 0.0])
CHUTE_RATE_FLOOR = 0.5
SOLVER_FIT = "Solver-fit tensor"


def deviator(tensor):
    return tensor - (np.trace(tensor, axis1=-2, axis2=-1) / 3)[..., None, None] * IDENTITY


def read_cross_section(path):
    columns = ("type", "y", "z", "diameter", "vx", "vy", "vz",
               *(f"c_stress[{i}]" for i in range(1, 7)))
    with gzip.open(path, "rt") as handle:
        header = [handle.readline().split() for _ in range(9)]
        bounds = np.array(header[5:8], dtype=float)
        names = header[8][2:]
        values = np.loadtxt(handle, usecols=[names.index(key) for key in columns], ndmin=2)
    if header[8][:2] != ["ITEM:", "ATOMS"] or len(values) != int(header[3][0]):
        raise ValueError(f"Incomplete particle dump: {path}")
    return bounds, values[values[:, 0] == 1, 1:]


def cross_gradient(velocity, dy, dz):
    """Return L_ij = derivative_j velocity_i on a streamwise-periodic bed."""
    gradient = np.zeros((*velocity.shape, 3))
    gradient[..., 1] = (np.roll(velocity, -1, axis=0) - np.roll(velocity, 1, axis=0)) / (2 * dy)
    gradient[..., 2] = np.gradient(velocity, dz, axis=1, edge_order=2)
    return gradient


def average_chute(files, diameter, solid_density, y_bins=48, z_bins=40, n_blocks=4,
                  z_extent_d=36):
    """Deposit sphere volumes, velocities and pair virials on a periodic y-z grid."""
    bounds, _ = read_cross_section(files[0])
    lower = bounds[1, 0]
    width = bounds[1, 1] - lower
    length = bounds[0, 1] - bounds[0, 0]
    dy = width / y_bins
    dz = z_extent_d * diameter / z_bins
    y = lower + dy * (np.arange(y_bins) + 0.5)
    z = dz * (np.arange(z_bins) + 0.5)
    cell_volume = length * dy * dz
    smooth_width = (0.8 * diameter / dy, 0.8 * diameter / dz, 0.0)
    total = np.zeros((y_bins, z_bins, 16))
    velocity_halves = np.zeros((2, y_bins, z_bins, 4))
    if not 2 <= n_blocks <= len(files):
        raise ValueError("Choose at least two time blocks with at least one frame each.")
    velocity_blocks = np.zeros((n_blocks, y_bins, z_bins, 4))
    stress_blocks = np.zeros((n_blocks, y_bins, z_bins, 6))
    block_counts = np.zeros(n_blocks, dtype=int)
    half = len(files) // 2

    for index, path in enumerate(files):
        _, particles = read_cross_section(path)
        yp, zp, dp = particles[:, :3].T
        velocity = particles[:, 3:6]
        if zp.min() < 0 or zp.max() >= z_bins * dz - dz:
            raise ValueError(f"Cross-section grid ends inside the mobile bed in {path}")
        volume = np.pi / 6 * dp**3
        pos = np.column_stack(((yp - lower) / dy - 0.5, zp / dz - 0.5))
        start = np.floor(pos).astype(int)
        frac = pos - start
        links = []
        for oy, oz in ((0, 0), (0, 1), (1, 0), (1, 1)):
            iy = (start[:, 0] + oy) % y_bins
            iz = np.clip(start[:, 1] + oz, 0, z_bins - 1)
            weight = ((frac[:, 0] if oy else 1 - frac[:, 0])
                      * (frac[:, 1] if oz else 1 - frac[:, 1]))
            links.append((iy, iz, weight))

        def deposit(values):
            grid = np.zeros((y_bins, z_bins, values.shape[1]))
            for iy, iz, weight in links:
                np.add.at(grid, (iy, iz), values * weight[:, None])
            return gaussian_filter(grid, smooth_width, mode=("wrap", "constant", "nearest"))

        moments = deposit(np.column_stack((volume, volume[:, None] * velocity, particles[:, 6:])))
        velocity_grid = np.divide(
            moments[..., 1:4], moments[..., :1],
            out=np.zeros_like(moments[..., 1:4]), where=moments[..., :1] > 0,
        )
        mean = sum((weight[:, None] * velocity_grid[iy, iz] for iy, iz, weight in links))
        peculiar = velocity - mean
        pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        covariance_moments = deposit(volume[:, None] * np.column_stack(
            [peculiar[:, a] * peculiar[:, b] for a, b in pairs]
        ))
        total += np.concatenate((moments, covariance_moments), axis=-1)
        velocity_halves[int(index >= half)] += moments[..., :4]
        block = index * n_blocks // len(files)
        velocity_blocks[block] += moments[..., :4]
        stress_blocks[block] += moments[..., 4:10] - solid_density * covariance_moments
        block_counts[block] += 1

    total /= len(files)
    packing = total[..., 0] / cell_volume
    specific = np.divide(total[..., 1:4], total[..., :1], out=np.zeros_like(total[..., 1:4]),
                         where=total[..., :1] > 0)
    covariance = np.divide(total[..., 10:], total[..., :1], out=np.zeros_like(total[..., 10:]),
                           where=total[..., :1] > 0)[..., VOIGT]
    contact = total[..., 4:10][..., VOIGT] / cell_volume
    kinetic = -solid_density * total[..., 10:][..., VOIGT] / cell_volume
    split_velocity = np.divide(
        velocity_halves[..., 1:], velocity_halves[..., :1],
        out=np.zeros_like(velocity_halves[..., 1:]), where=velocity_halves[..., :1] > 0,
    )
    block_velocity = np.divide(
        velocity_blocks[..., 1:], velocity_blocks[..., :1],
        out=np.zeros_like(velocity_blocks[..., 1:]), where=velocity_blocks[..., :1] > 0,
    )
    return dict(y=y, z=z, dy=dy, dz=dz, width=width, packing=packing, velocity=specific,
                covariance=covariance, total_stress=contact + kinetic,
                half_difference=split_velocity[1] - split_velocity[0], block_velocity=block_velocity,
                block_moments=velocity_blocks, cell_volume=cell_volume, block_counts=block_counts,
                block_stress=(stress_blocks / (cell_volume * block_counts[:, None, None, None]))[..., VOIGT])


def tensor_bases(gradient, rate_floor=0.0):
    strain = (gradient + gradient.swapaxes(-1, -2)) / 2
    strain_dev = deviator(strain)
    spin = (gradient - gradient.swapaxes(-1, -2)) / 2
    rate = np.sqrt(2 * np.sum(strain_dev**2, axis=(-2, -1)) + rate_floor**2)
    safe = np.maximum(rate, 1e-10)[..., None, None]
    b1 = 2 * strain_dev / safe
    b2 = 4 * deviator(strain @ strain) / safe**2
    b3 = 4 * (strain @ spin - spin @ strain) / safe**2
    return rate, b1, b2, b3


def inertia_and_theta(rate, covariance, pressure, diameter, solid_density):
    inertia = diameter * rate * np.sqrt(solid_density / pressure)
    temperature = np.trace(covariance, axis1=-2, axis2=-1) / 3
    theta = np.clip(solid_density * temperature / pressure, 1e-8, None)
    return inertia, theta


def transverse_temperature(covariance, axis):
    streamwise = np.einsum("i,...ij,j->...", axis, covariance, axis)
    return (np.trace(covariance, axis1=-2, axis2=-1) - streamwise) / 2


def published_mu(inertia, theta):
    """Kim and Kamrin (2023), Eqs. 16–18, evaluated on the calibrated I <= 1 range."""
    i = np.clip(inertia, 0, 1)
    factor = np.maximum(theta, 1e-8)**(-1 / 6)
    mu1 = (0.141 * i**0.21 + 0.132 * i**0.4 + 0.29 * i**0.8 - 0.050 * i**1.6) * factor
    mu2 = (0.093 * i**0.29 + 0.195 * i**1.2 - 0.035 * i**2) * factor
    return mu1, mu2, -0.045 * i


PUBLISHED_COEFFICIENTS = np.array([.141, .132, .29, -.050, .093, .195, -.035, -.045])


def published_mu_design(inertia, theta):
    i = np.clip(inertia, 0, 1)
    factor = np.maximum(theta, 1e-8)**(-1 / 6)
    design = np.zeros((*i.shape, 3, 8))
    design[..., 0, :4] = factor[..., None] * i[..., None]**np.array([.21, .4, .8, 1.6])
    design[..., 1, 4:7] = factor[..., None] * i[..., None]**np.array([.29, 1.2, 2.])
    design[..., 2, 7] = i
    return design


def published_deviator(pressure, bases, friction):
    b1, b2, b3 = bases
    mu1, mu2, mu3 = (np.asarray(value)[..., None, None] for value in friction)
    return np.asarray(pressure)[..., None, None] * (mu1 * b1 - mu2 * b2 - mu3 * b3)


def condition_inputs(gradient, pressure, packing, diameter, solid_density):
    scaled = gradient[..., :, 2] * (diameter * np.sqrt(solid_density / pressure))[..., None]
    return np.concatenate((packing[..., None], np.log(pressure)[..., None], scaled), axis=-1)


def tensor_design(bases, covariance, inertia):
    b1, b2, _ = bases
    scale = np.maximum(np.trace(covariance, axis1=-2, axis2=-1) / 3, 1e-12)
    anisotropy = deviator(covariance) / scale[..., None, None]
    tensors = (b1, b2, anisotropy, deviator(b1 @ anisotropy + anisotropy @ b1))
    rate_factor = inertia[..., None, None] / (inertia[..., None, None] + 0.05)
    return np.stack((*tensors, *(tensor * rate_factor for tensor in tensors)), axis=-1)


def gradient_tensor_design(bases, covariance, inertia, pressure, packing, solid_density):
    b1, b2, b3 = bases
    scale = np.maximum(np.trace(covariance, axis1=-2, axis2=-1) / 3, 1e-12)
    anisotropy = deviator(covariance) / scale[..., None, None]
    tensors = np.stack((b1, b2, b3, anisotropy, deviator(b1 @ anisotropy + anisotropy @ b1)), axis=-1)
    theta = solid_density * scale / pressure
    scalars = np.stack((
        np.ones_like(inertia), inertia / (inertia + 0.05),
        np.clip(np.log(theta / 0.002), -2, 2) / 2,
        np.clip((packing - 0.58) / 0.10, -1, 1),
    ), axis=-1)
    terms = tensors[..., :, None] * scalars[..., None, None, None, :]
    return terms.reshape(*pressure.shape, 3, 3, -1)


def steady_dissipation(stress, direction):
    product = np.sum(stress * direction, axis=(-2, -1))
    norm_sq = np.maximum(np.sum(direction**2, axis=(-2, -1)), 1e-12)
    correction = np.maximum(-product, 0) / norm_sq
    return stress + correction[..., None, None] * direction


class ChuteClosures:
    """Shared temperature closure and stress controls fitted only on planar data."""

    def __init__(self, gradient, covariance, pressure, packing, stress, diameter, solid_density, linear_mu):
        self.diameter = diameter
        self.solid_density = solid_density
        self.packing = float(np.mean(packing))
        self.linear_mu = linear_mu
        rate, *bases = tensor_bases(gradient)
        inertia, theta = inertia_and_theta(rate, covariance, pressure, diameter, solid_density)
        # Use a scalar transport surrogate based on planar states for all three solvers.
        theta_train = np.log(theta)
        self.theta_limits = np.quantile(theta_train, [0.01, 0.99])
        self.inertia_limits = np.quantile(inertia, [0.01, 0.99])
        self.temperature_fit = make_pipeline(StandardScaler(), Ridge(alpha=10))
        self.temperature_fit.fit(self.temperature_inputs(inertia, packing), theta_train)
        temperature = np.trace(covariance, axis1=-2, axis2=-1) / 3
        shape = deviator(covariance) / np.maximum(temperature, 1e-12)[..., None, None]
        shapes = np.stack(bases, axis=-1).reshape(-1, 3)
        self.covariance_fit = Ridge(alpha=10, fit_intercept=False).fit(shapes, shape.ravel())

        scaled_stress = deviator(stress) / pressure[..., None, None]
        local_base = linear_mu(inertia)[..., None, None] * bases[0]
        self.local_fit = make_pipeline(StandardScaler(), Ridge(alpha=10))
        x = condition_inputs(gradient, pressure, packing, diameter, solid_density)
        self.local_fit.fit(x, (scaled_stress - local_base).reshape(-1, 9))

        transverse_theta = solid_density * transverse_temperature(covariance, STREAMWISE) / pressure
        baseline = published_deviator(pressure, bases, published_mu(inertia, transverse_theta))
        features = tensor_design(bases, covariance, inertia)
        residual = scaled_stress - baseline / pressure[..., None, None]
        self.tensor_fit = Ridge(alpha=10, fit_intercept=False).fit(
            features.reshape(-1, features.shape[-1]), residual.ravel(),
        )

    def fit_stress_gradients(self, gradient, covariance, pressure, packing, stress, height, seeds):
        """Select regularization using complete planar packing-seed holdouts."""
        rate, *bases = tensor_bases(gradient)
        inertia, _ = inertia_and_theta(rate, covariance, pressure, self.diameter, self.solid_density)
        theta = self.solid_density * transverse_temperature(covariance, STREAMWISE) / pressure
        base = published_deviator(pressure, bases, published_mu(inertia, theta))
        residual = (deviator(stress) - base) / pressure[..., None, None]
        design = gradient_tensor_design(bases, covariance, inertia, pressure, packing, self.solid_density)
        n_features = design.shape[-1]
        normal = design[..., 2, 2, :] - design[..., 1, 1, :]
        target_normal = residual[..., 2, 2] - residual[..., 1, 1]
        edge_factor = self.diameter / (np.diff(height, axis=1) * (pressure[:, :-1] + pressure[:, 1:]) / 2)
        normal_gradient = np.diff(normal * pressure[..., None], axis=1) * edge_factor[..., None]
        target_gradient = np.diff(target_normal * pressure, axis=1) * edge_factor

        def moments(x, y):
            matrix, target = x.reshape(-1, n_features), y.ravel()
            count = len(target)
            return matrix.T @ matrix / count, matrix.T @ target / count, target @ target / count

        # Equal weight to independent packing seeds, even if they have different run counts.
        groups = []
        for seed in np.unique(seeds):
            subset = seeds == seed
            groups.append((
                moments(design[subset], residual[subset]),
                moments(normal[subset], target_normal[subset]),
                moments(normal_gradient[subset], target_gradient[subset]),
            ))
        if len(groups) < 2:
            raise ValueError("Stress-gradient calibration requires multiple planar seeds.")

        def combine(stats, weights):
            return tuple(sum(w * group[i] for w, group in zip(weights, stats, strict=True))
                         for i in range(3))

        def fit(stats, alpha, gradient_weight):
            moments_by_group = [combine(group, (1.0, 0.5, gradient_weight)) for group in stats]
            matrix, target, _ = (np.mean(values, axis=0) for values in zip(*moments_by_group))
            return np.linalg.solve(matrix + alpha * np.eye(n_features), target)

        candidates = []
        for gradient_weight in (0.0, 0.5, 2.0, 5.0):
            for alpha in (0.0001, 0.001, 0.01):
                errors = []
                for i, held in enumerate(groups):
                    weights = fit(groups[:i] + groups[i + 1:], alpha, gradient_weight)
                    matrix, target, energy = combine(held, (1.0, 0.5, 1.0))
                    errors.append(float(weights @ matrix @ weights - 2 * weights @ target + energy))
                candidates.append(dict(alpha=alpha, gradient_weight=gradient_weight,
                                       planar_cv_rmse=np.sqrt(max(np.mean(errors), 0))))
        best = min(candidates, key=lambda row: row["planar_cv_rmse"])
        self.stress_gradient_weights = fit(groups, best["alpha"], best["gradient_weight"])
        return candidates, best

    def temperature_inputs(self, inertia, packing):
        i = np.clip(inertia, *self.inertia_limits)
        return np.column_stack((np.log(np.maximum(i, 1e-6)).ravel(), packing.ravel()))

    def state(self, rate, bases, pressure, packing, measured_covariance=None):
        inertia = self.diameter * rate * np.sqrt(self.solid_density / pressure)
        if measured_covariance is not None:
            return inertia, measured_covariance
        theta = self.temperature_fit.predict(self.temperature_inputs(inertia, packing)).reshape(inertia.shape)
        temperature = np.exp(np.clip(theta, *self.theta_limits)) * pressure / self.solid_density
        shape = IDENTITY + sum(coefficient * basis for coefficient, basis in zip(
            self.covariance_fit.coef_, bases, strict=True,
        ))
        eig, vectors = np.linalg.eigh(shape)
        positive = np.maximum(eig, 0.05)
        normalized = 3 * positive / positive.sum(axis=-1, keepdims=True)
        covariance = (vectors * normalized[..., None, :]) @ vectors.swapaxes(-1, -2)
        return inertia, covariance * temperature[..., None, None]

    def evaluate(self, model, gradient, pressure, packing, measured_covariance=None, rate_floor=0.0,
                 flow_axis=STREAMWISE):
        rate, *bases = tensor_bases(gradient, rate_floor)
        inertia, covariance = self.state(rate, bases, pressure, packing, measured_covariance)
        theta = self.solid_density * transverse_temperature(covariance, flow_axis) / pressure
        refitted = model in ("Refitted Kim–Kamrin", "Refitted + tensor")
        frictions = (np.moveaxis(published_mu_design(inertia, theta) @ self.refit_coefficients, -1, 0)
                     if refitted else published_mu(inertia, theta))
        if model == "Local μ(I)":
            mu = self.linear_mu(inertia)
            return pressure[..., None, None] * mu[..., None, None] * bases[0], mu
        if model == "Local residual":
            local_mu = self.linear_mu(inertia)
            features = condition_inputs(gradient, pressure, packing, self.diameter, self.solid_density)
            correction = self.local_fit.predict(features.reshape(-1, features.shape[-1]))
            correction = deviator(correction.reshape(*pressure.shape, 3, 3))
            stress = pressure[..., None, None] * (local_mu[..., None, None] * bases[0] + correction)
            return stress, local_mu
        stress = published_deviator(pressure, bases, frictions)
        if model in ("Tensor correction", "Matched tensor", "Refitted + tensor"):
            features = tensor_design(bases, covariance, inertia)
            weights = (self.tensor_fit.coef_ if model == "Tensor correction" else
                       self.matched_residuals[model])
            correction = features @ weights
            stress += pressure[..., None, None] * correction
        elif model == "Stress-gradient tensor":
            features = gradient_tensor_design(bases, covariance, inertia, pressure, packing, self.solid_density)
            correction = features @ self.stress_gradient_weights
            stress += pressure[..., None, None] * correction
            stress = steady_dissipation(stress, bases[0])
        elif model not in ("Kim–Kamrin", "Refitted Kim–Kamrin"):
            raise ValueError(f"Unknown closure {model}")
        return stress, frictions[0]


def axial_matrix(viscosity, dy, dz):
    """Positive finite-volume diffusion operator, periodic y and stress-free top."""
    ny, nz = viscosity.shape
    cells = np.arange(ny * nz).reshape(ny, nz)
    y_face = 0.5 * (viscosity + np.roll(viscosity, -1, axis=0)) / dy**2
    z_face = 0.5 * (viscosity[:, 1:] + viscosity[:, :-1]) / dz**2
    rows = np.r_[cells.ravel(), cells[:, :-1].ravel()]
    cols = np.r_[np.roll(cells, -1, axis=0).ravel(), cells[:, 1:].ravel()]
    weights = np.r_[y_face.ravel(), z_face.ravel()]
    off = sparse.coo_matrix((-weights, (rows, cols)), shape=(cells.size, cells.size)).tocsr()
    off = off + off.T
    diagonal = -np.asarray(off.sum(axis=1)).ravel()
    diagonal[cells[:, 0]] += 2 * viscosity[:, 0] / dz**2
    return off + sparse.diags(diagonal)


def transverse_velocity(viscosity, stress, dy, dz):
    """One-way cross-plane Stokes solve with a discrete streamfunction."""
    velocity, divergence = transverse_responses(viscosity, stress[..., None], dy, dz)
    return velocity[..., 0], float(divergence[0])


def transverse_operators(ny, nz, dy, dz):
    rows = np.arange(ny)
    ones = np.ones(ny)
    right = sparse.coo_matrix((ones, (rows, (rows + 1) % ny)), shape=(ny, ny)).tocsr()
    dy1 = (right - right.T) / (2 * dy)
    dy2 = (right + right.T - 2 * sparse.eye(ny)) / dy**2
    dz1 = sparse.diags((-1, 1), (-1, 1), shape=(nz, nz), format="lil")
    dz2 = sparse.diags((1, -2, 1), (-1, 0, 1), shape=(nz, nz), format="lil")
    # Odd ghosts enforce impermeable faces in the streamfunction.
    dz1[0, 0], dz1[-1, -1] = 1, -1
    dz2[0, 0] = dz2[-1, -1] = -3
    Dy = sparse.kron(dy1, sparse.eye(nz), format="csr")
    Dz = sparse.kron(sparse.eye(ny), dz1.tocsr() / (2 * dz), format="csr")
    Dyy = sparse.kron(dy2, sparse.eye(nz), format="csr")
    Dzz = sparse.kron(sparse.eye(ny), dz2.tocsr() / dz**2, format="csr")
    # Fix the first center to zero for the approximate no-slip base.
    active = np.arange(ny * nz) % nz != 0
    yz = (Dy @ Dz)[:, active]
    shear = (Dzz - Dyy)[:, active]
    return Dy, Dz, active, yz, shear


def transverse_responses(viscosity, stresses, dy, dz):
    """Solve once per stress field, with all right-hand sides sharing one factorization."""
    ny, nz = viscosity.shape
    n_fields = stresses.shape[-1]
    Dy, Dz, active, yz, shear = transverse_operators(ny, nz, dy, dz)
    eta = sparse.diags(viscosity.ravel())
    lhs = 4 * yz.T @ eta @ yz + shear.T @ eta @ shear
    normal = (stresses[..., 2, 2, :] - stresses[..., 1, 1, :]).reshape(-1, n_fields)
    forcing = yz.T @ normal - shear.T @ stresses[..., 1, 2, :].reshape(-1, n_fields)
    stream = np.zeros((ny * nz, n_fields))
    stream[active] = splu(lhs.tocsc()).solve(forcing)
    transverse = np.stack((Dz @ stream, -Dy @ stream), axis=1).reshape(ny, nz, 2, n_fields)
    divergence = Dy @ transverse[..., 0, :].reshape(-1, n_fields)
    divergence += Dz @ transverse[..., 1, :].reshape(-1, n_fields)
    return transverse, np.max(np.abs(divergence), axis=0)


def axial_stress_and_viscosity(model, closures, streamwise, pressure, dy, dz):
    """Evaluate axial-state stress and the scalar resistance used by the chute solver."""
    axial = np.zeros((*streamwise.shape, 3))
    axial[..., 0] = streamwise
    gradient = cross_gradient(axial, dy, dz)
    strain_rate, *_ = tensor_bases(gradient, CHUTE_RATE_FLOOR)
    packing = np.full_like(pressure, closures.packing)
    stress, mu = closures.evaluate(model, gradient, pressure, packing, rate_floor=CHUTE_RATE_FLOOR)
    base_viscosity = np.maximum(pressure * mu / strain_rate, 1e-3)
    axial_gradient = gradient[..., 0, 1:]
    correction = stress[..., 0, 1:] - base_viscosity[..., None] * axial_gradient
    ratio = np.sum(correction * axial_gradient, axis=-1) / (strain_rate**2 * base_viscosity)
    viscosity = base_viscosity * (1 + np.clip(ratio, -0.8, 2.0))
    return stress, viscosity, (ratio < -0.8) | (ratio > 2.0)


def solve_chute(model, closures, width, height, floor, tan_theta, gravity, ny=48, nz=28):
    """Steady axial momentum with a one-way incompressible transverse correction."""
    dy, dz = width / ny, height / nz
    y = dy * (np.arange(ny) + 0.5)
    z = floor + dz * (np.arange(nz) + 0.5)
    packing = np.full((ny, nz), closures.packing)
    density = closures.solid_density * closures.packing
    normal_gravity = gravity / np.sqrt(1 + tan_theta**2)
    pressure = np.broadcast_to(density * normal_gravity * (floor + height - z), packing.shape)
    sign = np.where((y >= width / 4) & (y < 3 * width / 4), 1, -1)
    source = np.broadcast_to((density * normal_gravity * tan_theta * sign)[:, None], packing.shape)
    velocity = np.zeros((*packing.shape, 3))
    source_flat = source.ravel()
    source_norm = max(np.linalg.norm(source_flat), 1e-12)

    def axial_state(streamwise):
        stress, viscosity, _ = axial_stress_and_viscosity(model, closures, streamwise, pressure, dy, dz)
        matrix = axial_matrix(viscosity, dy, dz)
        residual = np.linalg.norm(matrix @ streamwise.ravel() - source_flat) / source_norm
        return residual, matrix, viscosity, stress

    streamwise = velocity[..., 0]
    residual, matrix, viscosity, stress = axial_state(streamwise)
    for iteration in range(1, 261):
        if residual < 0.003:
            break
        update = spsolve(matrix, source_flat).reshape(packing.shape) - streamwise
        for relaxation in (1.0, 0.65, 0.35, 0.15, 0.05, 0.01):
            proposal = streamwise + relaxation * update
            trial = axial_state(proposal)
            if trial[0] < residual:
                streamwise = proposal
                residual, matrix, viscosity, stress = trial
                break
        else:
            break
    if residual >= 0.003:
        # The bounded shear correction can make Picard updates stall.
        factor = splu(matrix.tocsc())

        def preconditioned_residual(values):
            candidate = values.reshape(packing.shape)
            _, operator, _, _ = axial_state(candidate)
            return factor.solve(operator @ values - source_flat)

        try:
            improved = newton_krylov(
                preconditioned_residual, streamwise.ravel(), maxiter=18, f_tol=1e-6,
            )
        except NoConvergence as stalled:
            improved = stalled.args[0]
        proposal = improved.reshape(packing.shape)
        trial = axial_state(proposal)
        if trial[0] < residual:
            streamwise = proposal
            residual, matrix, viscosity, stress = trial
    velocity[..., 0] = streamwise
    transverse, divergence = transverse_velocity(viscosity, stress, dy, dz)
    velocity[..., 1:] = transverse
    return dict(y=y, z=z, velocity=velocity, pressure=pressure, picard_iterations=iteration,
                viscosity=viscosity, stress=stress, momentum_residual=residual,
                divergence=divergence, converged=residual < 0.003)


def vector_rms(values):
    return np.sqrt(np.mean(np.sum(values**2, axis=-1)))


def chute_observation(case, files, diameter, solid_density, bulk_packing, *, nz=32):
    """Bring DEM mean fields and eight time blocks onto the benchmark solver grid."""
    _, width_cells, packing_depth = case["packing_cells"]
    ny = 4 * round(48 * width_cells / (4 * 40))
    extent = max(36, packing_depth + 8)
    data = average_chute(files, diameter, solid_density, y_bins=ny,
                         z_bins=round(40 * extent / 36), n_blocks=8, z_extent_d=extent)
    bounds, grains = read_cross_section(files[0])
    length = bounds[0, 1] - bounds[0, 0]
    width = data["width"]
    height = (np.pi / 6 * np.sum(grains[:, 2]**3)) / (length * width * bulk_packing)
    floor = 3.5 * diameter
    dy, dz = width / ny, height / nz
    y = dy * (np.arange(ny) + 0.5)
    z = floor + dz * (np.arange(nz) + 0.5)
    yy, zz = np.meshgrid(y, z, indexing="ij")
    points = np.stack((yy, zz), axis=-1)

    def sample(field):
        return RegularGridInterpolator((data["y"], data["z"]), field)(points)

    central = (yy > width / 4) & (yy < 3 * width / 4)
    mask = central & (sample(data["packing"]) > 0.4) & (zz > 5 * diameter)
    if not np.any(mask):
        raise ValueError(f"{case['run']}: no dense cells in the scoring region")
    velocity = sample(data["velocity"])
    blocks = np.stack([sample(block) for block in data["block_velocity"]])
    first, last = np.split(blocks[:, mask, 1:], 2)
    drift = vector_rms(sample(data["half_difference"])[mask, 1:])
    variance = (first.var(axis=0, ddof=1) + last.var(axis=0, ddof=1)) / len(first)
    noise_floor = np.sqrt(variance.sum(axis=-1).mean())
    signal = vector_rms(velocity[mask, 1:])
    # Compare the two half-window maps against a relative tolerance plus sampling noise.
    drift_limit = 0.30 * signal + 2 * noise_floor
    audit = dict(map_passed=bool(drift <= drift_limit), signal_mm_s=1000 * signal,
                 half_drift_mm_s=1000 * drift, drift_limit_mm_s=1000 * drift_limit,
                 block_scatter_mm_s=1000 * vector_rms(blocks[:, mask, 1:] - velocity[mask, 1:]))
    return dict(y=y, z=z, width=width, height=height, floor=floor, mask=mask,
                velocity=velocity, blocks=blocks, stress=sample(data["total_stress"]), audit=audit,
                packing=sample(data["packing"]),
                block_moments=np.stack([sample(block) for block in data["block_moments"]])
                / data["cell_volume"], block_counts=data["block_counts"],
                stress_blocks=np.stack([sample(block) for block in data["block_stress"]]),
                solver_args=(width, height, floor, case["tan_theta"], case["gravity_m_s2"], ny, nz))


def cross_plane_stress_terms(flow, closures):
    """Pressure-scaled, traceless cross-plane corrections to the original tensor law."""
    dy, dz = flow["y"][1] - flow["y"][0], flow["z"][1] - flow["z"][0]
    axial_velocity = np.zeros_like(flow["velocity"])
    axial_velocity[..., 0] = flow["velocity"][..., 0]
    rate, *bases = tensor_bases(cross_gradient(axial_velocity, dy, dz), CHUTE_RATE_FLOOR)
    pressure = flow["pressure"]
    packing = np.full_like(pressure, closures.packing)
    inertia, covariance = closures.state(rate, bases, pressure, packing)
    # Reuse the original B2 and fluctuation anisotropy terms and their inertial modulation.
    design = tensor_design(bases, covariance, inertia)[..., [1, 2, 5, 6]]
    normal = 0.5 * (design[..., 2, 2, :] - design[..., 1, 1, :])
    terms = np.zeros_like(design)
    terms[..., 2, 2, :] = normal
    terms[..., 1, 1, :] = -normal
    terms[..., 1, 2, :] = terms[..., 2, 1, :] = design[..., 1, 2, :]
    return pressure[..., None, None, None] * terms


def cross_plane_components(stress):
    """Give normal and shear parts the same weight in the cross-plane tensor norm."""
    return np.stack((stress[..., 2, 2] - stress[..., 1, 1], 2 * stress[..., 1, 2]), axis=-1)


def fit_solver_correction(records, closures, objectives=((1., .25), (1., 1.), (1., 4.))):
    """Choose a four-term correction by leaving out all runs of one geometry at a time."""
    groups = {}

    def moments(design, target):
        n_terms = design.shape[-1]
        x, y = design.reshape(-1, n_terms), target.ravel()
        return x.T @ x / len(y), x.T @ y / len(y), y @ y / len(y)

    for geometry, observation, base in records:
        mask = observation["mask"]
        dy, dz = base["y"][1] - base["y"][0], base["z"][1] - base["z"][0]
        terms = cross_plane_stress_terms(base, closures)
        responses, _ = transverse_responses(base["viscosity"], terms, dy, dz)
        measured_velocity = observation["velocity"][mask, 1:]
        velocity_scale = max(vector_rms(measured_velocity), 1e-4)
        velocity_target = measured_velocity - base["velocity"][mask, 1:]
        pressure = base["pressure"][mask, None]
        measured_stress = cross_plane_components(observation["stress"][mask]) / pressure
        stress_target = measured_stress - cross_plane_components(base["stress"][mask]) / pressure
        stress_design = np.moveaxis(cross_plane_components(np.moveaxis(terms[mask], -1, 0)), 0, -1)
        stress_scale = max(vector_rms(measured_stress), 0.05)
        groups.setdefault(geometry, []).append((
            moments(responses[mask] / velocity_scale, velocity_target / velocity_scale),
            moments(stress_design / pressure[..., None] / stress_scale, stress_target / stress_scale),
        ))
    if len(groups) < 2:
        raise ValueError("Solver correction needs accepted chutes from at least two development geometries.")

    def average(stats):
        return tuple(np.mean(values, axis=0) for values in zip(*stats, strict=True))

    # Equal influence across geometries, then equal influence across packing seeds in each geometry.
    by_geometry = [tuple(average(entries) for entries in zip(*runs, strict=True))
                   for runs in groups.values()]
    leave_out = [tuple(average(entries) for entries in zip(
        *(by_geometry[:i] + by_geometry[i + 1:]), strict=True,
    )) for i in range(len(by_geometry))]
    all_groups = tuple(average(entries) for entries in zip(*by_geometry, strict=True))

    def fit(stats, alpha, velocity_weight, stress_weight):
        (v_xx, v_xy, _), (s_xx, s_xy, _) = stats
        return np.linalg.solve(velocity_weight * v_xx + stress_weight * s_xx
                               + alpha * np.eye(len(v_xy)),
                               velocity_weight * v_xy + stress_weight * s_xy)

    def loss(weights, stats):
        xx, xy, yy = stats
        return max(float(weights @ xx @ weights - 2 * weights @ xy + yy), 0)

    candidates = []
    for alpha in (0.003, 0.03, 0.3):
        for velocity_weight, stress_weight in objectives:
            fold_weights = [fit(stats, alpha, velocity_weight, stress_weight) for stats in leave_out]
            velocity_losses, stress_losses = zip(*[
                (loss(weights, velocity), loss(weights, stress))
                for weights, (velocity, stress) in zip(fold_weights, by_geometry, strict=True)
            ], strict=True)
            candidates.append(dict(alpha=alpha, velocity_weight=velocity_weight, stress_weight=stress_weight,
                                   velocity_cv_relative_rmse=np.sqrt(2 * np.mean(velocity_losses)),
                                   stress_cv_relative_rmse=np.sqrt(2 * np.mean(stress_losses))))
    best = min(candidates, key=lambda row: row["velocity_cv_relative_rmse"])
    return fit(all_groups, best["alpha"], best["velocity_weight"], best["stress_weight"]), candidates, best


def apply_solver_correction(flow, closures, weights):
    """Apply exactly the stress change used by the calibration's linear responses."""
    dy, dz = flow["y"][1] - flow["y"][0], flow["z"][1] - flow["z"][0]
    stress = flow["stress"] + cross_plane_stress_terms(flow, closures) @ weights
    transverse, divergence = transverse_velocity(flow["viscosity"], stress, dy, dz)
    velocity = flow["velocity"].copy()
    velocity[..., 1:] = transverse
    return dict(flow, velocity=velocity, stress=stress, divergence=divergence)


def chute_circulation(velocity, observation):
    """Signed circulation of two fixed interior loops, positive counterclockwise in y-z."""
    width, height, floor = (observation[key] for key in ("width", "height", "floor"))
    y, z = observation["y"], observation["z"]
    j = np.flatnonzero((z >= floor + 0.25 * height) & (z <= floor + 0.65 * height))

    def loop(low, high):
        i = np.flatnonzero((y >= low * width) & (y <= high * width))
        bottom_left, top_right = (i[0], j[0]), (i[-1], j[-1])
        if not observation["mask"][np.ix_(i, j)].all():
            return np.full(velocity.shape[:-3], np.nan)
        v, w = velocity[..., 1], velocity[..., 2]
        return (np.trapz(v[..., i, bottom_left[1]] - v[..., i, top_right[1]], y[i], axis=-1)
                + np.trapz(w[..., top_right[0], j] - w[..., bottom_left[0], j], z[j], axis=-1))

    return np.stack((loop(0.28, 0.47), loop(0.53, 0.72)), axis=-1)


def score_chute(flow, observation):
    mask = observation["mask"]
    error = flow["velocity"][mask] - observation["velocity"][mask]
    block_error = flow["velocity"][mask, 1:] - observation["blocks"][:, mask, 1:]
    block_rmse = 1000 * np.sqrt(np.mean(np.sum(block_error**2, axis=-1), axis=-1))
    measured = chute_circulation(observation["blocks"], observation)
    circulation = chute_circulation(flow["velocity"], observation)
    clockwise = np.all(measured < 0, axis=0)
    counterclockwise = np.all(measured > 0, axis=0)
    consistent = clockwise | counterclockwise
    direction_match = (clockwise & (circulation < 0)) | (counterclockwise & (circulation > 0))
    stress_error = cross_plane_components(flow["stress"][mask] - observation["stress"][mask])
    return dict(transverse_mm_s=1000 * vector_rms(error[:, 1:]), block_rmse=block_rmse,
                downstream_mm_s=1000 * np.sqrt(np.mean(error[:, 0]**2)),
                cross_stress_pa=vector_rms(stress_error), matched_vortices=int(direction_match.sum()),
                resolved_vortices=int(consistent.sum()), converged=flow["converged"],
                axial_residual=flow["momentum_residual"], divergence_s_1=flow["divergence"])
