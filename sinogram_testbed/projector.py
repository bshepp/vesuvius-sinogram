"""Forward projection of continuous fields; oracle and noise utilities.

The quadrature projector never rasterizes: it evaluates the continuous
field at Gauss-Legendre nodes along each ray (spec 'Approach decision').
"""
from __future__ import annotations

import numpy as np

from .geometry import ParallelGeometry, gauss_legendre_line, ray_points

ORACLE_MIN_SIN = 0.087  # sin(5 deg): closed form diverges near tangency


def quadrature_project(
    field, geometry: ParallelGeometry, pts_per_panel: int = 3
) -> np.ndarray:
    s, w = gauss_legendre_line(geometry.r_max, pts_per_panel)
    sino = np.empty((geometry.n_angles, geometry.n_bins))
    for k, th in enumerate(geometry.angles):
        pts = ray_points(th, geometry.bin_centers, s)
        sino[k] = field(pts) @ w
    if not np.all(np.isfinite(sino)):
        raise FloatingPointError("non-finite values in projected sinogram")
    return sino


def gaussian_ridge_line_integral(
    ray_angle: float, ridge_dir: np.ndarray, amplitude: float, sigma: float
) -> float:
    """Line integral of an infinite Gaussian ridge crossed by any ray.

    Independent of detector coordinate: integral = A*sqrt(2*pi)*sigma/|sin(phi)|
    with phi the ray/ridge crossing angle. Valid only away from tangency
    (|sin phi| >= ORACLE_MIN_SIN) and, for finite sheets, for rays crossing
    far (>~5 sigma) from the endpoints - callers must ensure the latter.
    """
    ray_dir = np.array([-np.sin(ray_angle), np.cos(ray_angle)])
    u = np.asarray(ridge_dir, dtype=float)
    u = u / np.linalg.norm(u)
    sin_phi = abs(ray_dir[0] * u[1] - ray_dir[1] * u[0])
    if sin_phi < ORACLE_MIN_SIN:
        raise ValueError(
            f"ray/ridge crossing sine {sin_phi:.4f} below validity floor"
        )
    return amplitude * np.sqrt(2.0 * np.pi) * sigma / sin_phi


def check_quadrature_convergence(
    field,
    geometry: ParallelGeometry,
    angle_indices,
    tol: float = 1e-4,
    pts_per_panel: int = 3,
) -> float:
    """Re-integrate selected angles at doubled order; return max rel. diff."""
    s1, w1 = gauss_legendre_line(geometry.r_max, pts_per_panel)
    s2, w2 = gauss_legendre_line(geometry.r_max, 2 * pts_per_panel)
    worst = 0.0
    for k in angle_indices:
        th = geometry.angles[k]
        p1 = field(ray_points(th, geometry.bin_centers, s1)) @ w1
        p2 = field(ray_points(th, geometry.bin_centers, s2)) @ w2
        scale = max(np.max(np.abs(p2)), 1e-30)
        worst = max(worst, float(np.max(np.abs(p1 - p2)) / scale))
    if worst > tol:
        raise FloatingPointError(
            f"quadrature not converged: rel diff {worst:.2e} > tol {tol:.2e}"
        )
    return worst


def apply_poisson_noise(sino: np.ndarray, i0: float, rng: np.random.Generator) -> np.ndarray:
    """Transmission Poisson noise: I ~ Poisson(i0*exp(-p)); p' = -ln(I/i0)."""
    counts = rng.poisson(i0 * np.exp(-sino)).astype(float)
    counts = np.maximum(counts, 1.0)  # avoid log(0) on zero-count bins
    noisy = -np.log(counts / i0)
    # Defensive: unreachable for finite inputs (counts are clamped >= 1),
    # kept per the project-wide finite-output guarantee.
    if not np.all(np.isfinite(noisy)):
        raise FloatingPointError("non-finite values in noisy sinogram")
    return noisy


def project_centers_1d(centers, coeffs, footprint, half_extent, geometry):
    """Exact sinogram of a sum of radial kernels via 1D center projection.

    For each angle, t_j = centers . omega; each center deposits
    coeff_j * footprint(|r - t_j|) into detector bins within half_extent.
    """
    bins = geometry.bin_centers
    pitch = geometry.bin_pitch
    h = int(np.ceil(half_extent / pitch))
    offsets = np.arange(-h, h + 1)
    sino = np.zeros((geometry.n_angles, geometry.n_bins))
    for k, th in enumerate(geometry.angles):
        omega = np.array([np.cos(th), np.sin(th)])
        t = centers @ omega
        i0 = np.rint((t - bins[0]) / pitch).astype(int)
        idx = i0[:, None] + offsets[None, :]
        valid = (idx >= 0) & (idx < geometry.n_bins)
        idx_c = np.clip(idx, 0, geometry.n_bins - 1)
        d = np.abs(bins[idx_c] - t[:, None])
        contrib = coeffs[:, None] * footprint(d) * ((d <= half_extent) & valid)
        np.add.at(sino[k], idx_c.ravel(), contrib.ravel())
    if not np.all(np.isfinite(sino)):
        raise FloatingPointError("non-finite values in analytic RBF sinogram")
    return sino


def gaussian_chord_footprint(sigma: float):
    const = np.sqrt(2.0 * np.pi) * sigma

    def footprint(d: np.ndarray) -> np.ndarray:
        return const * np.exp(-np.asarray(d) ** 2 / (2.0 * sigma**2))

    return footprint, 4.0 * sigma


def wendland_chord_footprint(radius: float, n_tab: int = 8192, gl_pts: int = 200):
    """Tabulated chord integral F(d) = ∫ phi(sqrt(d^2+s^2)) ds of Wendland C2."""

    def phi(r):
        q = np.asarray(r, dtype=float) / radius
        return np.where(q < 1.0, (1.0 - q) ** 4 * (4.0 * q + 1.0), 0.0)

    d_tab = np.linspace(0.0, radius, n_tab)
    x, w = np.polynomial.legendre.leggauss(gl_pts)
    smax = np.sqrt(np.maximum(radius**2 - d_tab**2, 0.0))
    # chord is symmetric: integrate s in [-smax, smax] via GL on [-1, 1]
    rr = np.hypot(d_tab[:, None], smax[:, None] * x[None, :])
    f_tab = smax * np.sum(w[None, :] * phi(rr), axis=1)

    def footprint(d: np.ndarray) -> np.ndarray:
        d = np.asarray(d, dtype=float)
        out = np.interp(d, d_tab, f_tab, right=0.0)
        return np.where(d <= radius, out, 0.0)

    return footprint, radius
