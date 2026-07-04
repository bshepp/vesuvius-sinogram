import numpy as np
import pytest
from sinogram_testbed.geometry import ParallelGeometry
from sinogram_testbed.phantoms import StraightSheet, parallel_sheets
from sinogram_testbed.projector import (
    apply_poisson_noise,
    check_quadrature_convergence,
    gaussian_ridge_line_integral,
    quadrature_project,
)

GEO = ParallelGeometry(n_angles=12, n_bins=41, r_max=20.0)


def test_projection_matches_gaussian_ridge_oracle():
    # long horizontal sheet through origin; central rays behave as infinite ridge
    sheet = StraightSheet(p0=(-90.0, 0.0), p1=(90.0, 0.0), amplitude=1.0, fwhm=1.5)
    # r_max generous so the quadrature s-range covers the ridge crossing
    # with wide margin (truncation error must stay below the 1e-4 tolerance)
    geo = ParallelGeometry(n_angles=7, n_bins=61, r_max=30.0)
    sino = quadrature_project(sheet.evaluate, geo)
    u = np.array([1.0, 0.0])
    for k, th in enumerate(geo.angles):
        if abs(np.cos(th)) < 0.35:  # skip near-tangent angles (finite length)
            continue
        expected = gaussian_ridge_line_integral(th, u, 1.0, sheet.sigma)
        # central bins r in [-2, 2]: crossing point x = r/cos(th) stays
        # far from the sheet endpoints, so the ridge behaves as infinite
        assert np.allclose(sino[k, 28:33], expected, rtol=1e-4)


def test_oracle_validity_region():
    with pytest.raises(ValueError):
        gaussian_ridge_line_integral(np.pi / 2, np.array([1.0, 0.0]), 1.0, 0.6)


def test_projection_symmetric_phantom():
    sino = quadrature_project(parallel_sheets(d=2.0).evaluate, GEO)
    assert sino.shape == (12, 41)
    assert np.all(np.isfinite(sino))
    # phantom symmetric under (x,y) -> (-x,-y): p(theta, r) == p(theta, -r)
    assert np.allclose(sino, sino[:, ::-1], atol=1e-8)


def test_projection_raises_on_nonfinite_field():
    def bad(pts):
        return np.full(pts.shape[:-1], np.nan)

    with pytest.raises(FloatingPointError):
        quadrature_project(bad, GEO)


def test_convergence_check_passes_for_smooth_field():
    err = check_quadrature_convergence(
        parallel_sheets(d=2.0).evaluate, GEO, angle_indices=[0, 6], tol=1e-4
    )
    assert err < 1e-4


def test_convergence_check_raises_for_underresolved_field():
    def wiggly(pts):
        return np.sin(50.0 * pts[..., 0]) * np.sin(50.0 * pts[..., 1])

    with pytest.raises(FloatingPointError):
        check_quadrature_convergence(wiggly, GEO, angle_indices=[3], tol=1e-10)


def test_poisson_noise_deterministic_and_unbiased():
    sino = np.full((4, 8), 0.5)
    rng1 = np.random.default_rng(0)
    rng2 = np.random.default_rng(0)
    n1 = apply_poisson_noise(sino, i0=1e6, rng=rng1)
    n2 = apply_poisson_noise(sino, i0=1e6, rng=rng2)
    assert np.array_equal(n1, n2)
    assert abs(n1.mean() - 0.5) < 5e-3  # high photon count: nearly unbiased
