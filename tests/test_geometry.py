import numpy as np
from sinogram_testbed.geometry import Grid, ParallelGeometry, gauss_legendre_line, ray_points


def test_grid_node_coords_are_half_integer_centers():
    g = Grid(n=256, pitch=1.0)
    c = g.node_coords()
    assert c.shape == (256,)
    assert c[0] == -127.5 and c[-1] == 127.5
    assert np.allclose(np.diff(c), 1.0)


def test_grid_sample_points_orientation():
    g = Grid(n=4, pitch=1.0)
    pts = g.sample_points()
    assert pts.shape == (4, 4, 2)
    c = g.node_coords()
    # pts[i, j] = (x=c[j], y=c[i])
    assert np.allclose(pts[1, 3], [c[3], c[1]])


def test_parallel_geometry_defaults():
    geo = ParallelGeometry()
    a = geo.angles
    assert a.shape == (500,)
    assert a[0] == 0.0 and a[-1] < np.pi  # endpoint excluded
    b = geo.bin_centers
    assert b.shape == (363,)
    assert b[0] == -181.0 and b[-1] == 181.0
    assert np.allclose(np.diff(b), 1.0)


def test_gauss_legendre_integrates_cubics_exactly():
    s, w = gauss_legendre_line(r_max=181.0, pts_per_panel=3)
    assert np.isclose(w.sum(), 362.0)                 # ∫ 1 ds
    assert np.isclose(np.sum(w * s), 0.0, atol=1e-8)  # odd
    assert np.isclose(np.sum(w * s**2), 2 * 181.0**3 / 3, rtol=1e-12)
    assert np.isclose(np.sum(w * s**3), 0.0, atol=1e-6)


def test_ray_points_geometry():
    s = np.array([0.0])
    r = np.array([5.0])
    pts = ray_points(0.0, r, s)          # θ=0: ω=(1,0)
    assert pts.shape == (1, 1, 2)
    assert np.allclose(pts[0, 0], [5.0, 0.0])
    pts = ray_points(np.pi / 2, r, np.array([2.0]))  # ω=(0,1), perp=(-1,0)
    assert np.allclose(pts[0, 0], [-2.0, 5.0])
