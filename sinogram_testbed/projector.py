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
