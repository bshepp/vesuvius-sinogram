import numpy as np
from sinogram_testbed.geometry import Grid
from sinogram_testbed.bases import GaussianRBFBasis, WendlandRBFBasis, grid_kernel_matrix

GRID = Grid(n=32, pitch=1.0)


def _bump_samples(grid):
    pts = grid.sample_points()
    return np.exp(-(pts[..., 0] ** 2 + pts[..., 1] ** 2) / (2 * 3.0**2))


def test_kernel_matrix_symmetric_unit_diagonal():
    k = GaussianRBFBasis(width=1.0)
    K = grid_kernel_matrix(GRID, k.kernel, radius=4.0)
    assert K.shape == (1024, 1024)
    assert np.allclose(K.diagonal(), 1.0)
    assert (K - K.T).nnz == 0 or np.max(np.abs((K - K.T).data)) < 1e-14


def test_gaussian_rbf_collocation_reproduces_samples():
    samples = _bump_samples(GRID)
    f = GaussianRBFBasis(width=1.0).fit(samples, GRID)
    assert f.converged
    pts = GRID.sample_points().reshape(-1, 2)
    assert np.allclose(f(pts).reshape(32, 32), samples, atol=1e-5)


def test_wendland_rbf_collocation_reproduces_samples():
    samples = _bump_samples(GRID)
    f = WendlandRBFBasis(radius=2.5).fit(samples, GRID)
    assert f.converged
    pts = GRID.sample_points().reshape(-1, 2)
    assert np.allclose(f(pts).reshape(32, 32), samples, atol=1e-5)


def test_wendland_kernel_compact_support():
    k = WendlandRBFBasis(radius=2.5)
    r = np.array([0.0, 1.0, 2.5, 3.0])
    v = k.kernel(r)
    assert np.isclose(v[0], 1.0)
    assert 0 < v[1] < 1
    assert v[2] == 0.0 and v[3] == 0.0


def test_rbf_linearity():
    rng = np.random.default_rng(4)
    a = _bump_samples(GRID)
    b = rng.normal(scale=0.1, size=(32, 32)) * a  # keep support localized
    pts = rng.uniform(-10, 10, size=(100, 2))
    for basis in (GaussianRBFBasis(width=1.0), WendlandRBFBasis(radius=2.5)):
        lhs = basis.fit(2.0 * a + 3.0 * b, GRID)(pts)
        rhs = 2.0 * basis.fit(a, GRID)(pts) + 3.0 * basis.fit(b, GRID)(pts)
        assert np.allclose(lhs, rhs, atol=1e-4), basis.name


def test_active_center_culling():
    samples = _bump_samples(GRID)  # negligible weight far from origin
    f = GaussianRBFBasis(width=1.0).fit(samples, GRID)
    assert len(f.coeffs) < 1024  # far-field coefficients culled
    far = f(np.array([[15.0, 15.0]]))
    assert abs(far[0]) < 1e-6
