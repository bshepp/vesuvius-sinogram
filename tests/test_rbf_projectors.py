import numpy as np
from sinogram_testbed.geometry import Grid, ParallelGeometry
from sinogram_testbed.bases import GaussianRBFBasis, WendlandRBFBasis
from sinogram_testbed.phantoms import parallel_sheets
from sinogram_testbed.projector import (
    gaussian_chord_footprint,
    project_centers_1d,
    quadrature_project,
    wendland_chord_footprint,
)

GRID = Grid(n=64, pitch=1.0)
GEO = ParallelGeometry(n_angles=16, n_bins=65, r_max=32.0)


def _fitted(basis):
    pts = GRID.sample_points()
    samples = parallel_sheets(d=2.0, length=40.0).evaluate(pts)
    return basis.fit(samples, GRID)


def test_gaussian_footprint_closed_form():
    fp, ext = gaussian_chord_footprint(sigma=0.8)
    assert np.isclose(fp(np.array([0.0]))[0], np.sqrt(2 * np.pi) * 0.8)
    assert np.isclose(ext, 3.2)


def test_wendland_footprint_matches_direct_quadrature():
    fp, ext = wendland_chord_footprint(radius=2.5)
    basis = WendlandRBFBasis(radius=2.5)
    # direct high-order quadrature of the chord integral at a few distances
    x, w = np.polynomial.legendre.leggauss(200)
    for d in (0.0, 0.7, 1.9, 2.4):
        smax = np.sqrt(2.5**2 - d**2)
        direct = smax * np.sum(w * basis.kernel(np.hypot(d, smax * x)))
        assert np.isclose(fp(np.array([d]))[0], direct, rtol=1e-6, atol=1e-8)
    assert fp(np.array([2.6]))[0] == 0.0  # beyond support


def test_analytic_gaussian_projection_matches_quadrature():
    basis = GaussianRBFBasis(width=1.0)
    f = _fitted(basis)
    analytic = basis.project(f, GEO)
    quad = quadrature_project(f.evaluate, GEO)
    scale = np.max(np.abs(quad))
    assert np.max(np.abs(analytic - quad)) / scale < 1e-3


def test_analytic_wendland_projection_matches_quadrature():
    basis = WendlandRBFBasis(radius=2.5)
    f = _fitted(basis)
    analytic = basis.project(f, GEO)
    quad = quadrature_project(f.evaluate, GEO)
    scale = np.max(np.abs(quad))
    assert np.max(np.abs(analytic - quad)) / scale < 1e-3


def test_project_centers_engine_single_center():
    fp, ext = gaussian_chord_footprint(sigma=1.0)
    sino = project_centers_1d(
        np.array([[3.0, 0.0]]), np.array([2.0]), fp, ext, GEO
    )
    # at theta=0 (omega=(1,0)) the center projects to t=3.0
    k = 0
    r = GEO.bin_centers
    expected = 2.0 * fp(np.abs(r - 3.0)) * (np.abs(r - 3.0) <= ext)
    assert np.allclose(sino[k], expected, atol=1e-12)
