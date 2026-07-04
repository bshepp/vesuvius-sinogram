import numpy as np
from sinogram_testbed.geometry import Grid, ParallelGeometry
from sinogram_testbed.bases import BicubicBSplineBasis, BilinearBasis

GRID = Grid(n=64, pitch=1.0)


def _sample(fn):
    pts = GRID.sample_points()
    return fn(pts[..., 0], pts[..., 1])


def test_bilinear_reproduces_bilinear_fields():
    samples = _sample(lambda x, y: 2.0 + 0.5 * x - 0.25 * y + 0.01 * x * y)
    f = BilinearBasis().fit(samples, GRID)
    pts = np.array([[0.3, -1.7], [10.25, 5.5], [-20.0, 13.75]])
    expected = 2.0 + 0.5 * pts[:, 0] - 0.25 * pts[:, 1] + 0.01 * pts[:, 0] * pts[:, 1]
    assert np.allclose(f(pts), expected, rtol=1e-12)


def test_bilinear_interpolates_samples_at_nodes():
    rng = np.random.default_rng(1)
    samples = rng.normal(size=(64, 64))
    f = BilinearBasis().fit(samples, GRID)
    pts = GRID.sample_points().reshape(-1, 2)
    assert np.allclose(f(pts).reshape(64, 64), samples, atol=1e-12)


def test_bicubic_reproduces_cubic_polynomials_interior():
    samples = _sample(lambda x, y: 0.001 * x**3 - 0.002 * y**3 + 0.01 * x * y)
    f = BicubicBSplineBasis().fit(samples, GRID)
    # interior points only (mirror boundary distorts edges)
    pts = np.array([[0.4, 0.9], [-5.3, 7.1], [12.6, -9.9]])
    expected = 0.001 * pts[:, 0] ** 3 - 0.002 * pts[:, 1] ** 3 + 0.01 * pts[:, 0] * pts[:, 1]
    assert np.allclose(f(pts), expected, rtol=1e-6, atol=1e-8)


def test_bicubic_interpolates_samples_at_nodes():
    rng = np.random.default_rng(2)
    samples = rng.normal(size=(64, 64))
    f = BicubicBSplineBasis().fit(samples, GRID)
    pts = GRID.sample_points().reshape(-1, 2)
    inner = f(pts).reshape(64, 64)[4:-4, 4:-4]
    assert np.allclose(inner, samples[4:-4, 4:-4], atol=1e-8)


def test_linearity_of_grid_bases():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(64, 64)), rng.normal(size=(64, 64))
    pts = rng.uniform(-25, 25, size=(200, 2))
    for basis in (BilinearBasis(), BicubicBSplineBasis()):
        lhs = basis.fit(2.0 * a + 3.0 * b, GRID)(pts)
        rhs = 2.0 * basis.fit(a, GRID)(pts) + 3.0 * basis.fit(b, GRID)(pts)
        assert np.allclose(lhs, rhs, atol=1e-10), basis.name


def test_default_project_uses_quadrature():
    samples = _sample(lambda x, y: np.exp(-(x**2 + y**2) / 50.0))
    basis = BilinearBasis()
    f = basis.fit(samples, GRID)
    geo = ParallelGeometry(n_angles=4, n_bins=11, r_max=30.0)
    sino = basis.project(f, geo)
    assert sino.shape == (4, 11)
    assert np.all(np.isfinite(sino)) and sino.max() > 0
