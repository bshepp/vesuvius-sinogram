import numpy as np
from sinogram_testbed.phantoms import (
    ArcSheet,
    Phantom,
    StraightSheet,
    arc_sheets,
    converging_sheets,
    crossing_sheets,
    local_separation_cells,
    parallel_sheets,
)


def test_straight_sheet_distance_perpendicular_and_endpoint():
    s = StraightSheet(p0=(-10.0, 0.0), p1=(10.0, 0.0))
    pts = np.array([[0.0, 3.0], [15.0, 0.0], [-10.0, -4.0]])
    d = s.distance(pts)
    assert np.allclose(d, [3.0, 5.0, 4.0])  # interior, beyond end, at end


def test_sheet_profile_is_gaussian_with_fwhm():
    s = StraightSheet(p0=(-50.0, 0.0), p1=(50.0, 0.0), amplitude=2.0, fwhm=1.5)
    on = s.evaluate(np.array([[0.0, 0.0]]))
    at_half = s.evaluate(np.array([[0.0, 0.75]]))  # half of FWHM off-axis
    assert np.isclose(on[0], 2.0)
    assert np.isclose(at_half[0], 1.0, rtol=1e-6)  # half maximum


def test_arc_sheet_distance_on_and_off_arc():
    a = ArcSheet(center=(0.0, 0.0), radius=10.0, theta0=0.0, theta1=np.pi / 2)
    pts = np.array([[0.0, 12.0], [12.0, 0.0], [-12.0, 0.0]])
    d = a.distance(pts)
    assert np.isclose(d[0], 2.0)  # radially off the arc at 90 deg
    assert np.isclose(d[1], 2.0)  # radially off the arc at 0 deg
    # (-12, 0) is outside the angular span; nearest endpoint is (−...): (10*cos(pi/2)=0,10)
    assert np.isclose(d[2], np.hypot(12.0, 10.0))


def test_phantom_superposition_and_per_sheet():
    p = parallel_sheets(d=2.0)
    pts = np.array([[0.0, 1.0], [0.0, -1.0], [0.0, 0.0]])
    total = p.evaluate(pts)
    s0 = p.evaluate_sheet(0, pts)
    s1 = p.evaluate_sheet(1, pts)
    assert np.allclose(total, s0 + s1)
    assert len(p.sheets) == 2


def test_parallel_sheets_separation():
    p = parallel_sheets(d=1.0)
    # peaks at y = ±0.5 along the centerlines
    hi = p.evaluate(np.array([[0.0, 0.5], [0.0, -0.5]]))
    lo = p.evaluate(np.array([[0.0, 5.0]]))
    assert np.all(hi > 1.0)  # both sheets contribute at each centerline
    assert lo[0] < 1e-8


def test_arc_sheets_separation():
    p = arc_sheets(d=2.0, radius=80.0)
    # radial midline between arcs at the arc's angular center (90 deg): (0, 80)
    r_in = p.evaluate_sheet(0, np.array([[0.0, 79.0]]))
    r_out = p.evaluate_sheet(1, np.array([[0.0, 81.0]]))
    assert r_in[0] > 0.9 and r_out[0] > 0.9


def test_converging_sheets_touch_at_one_end():
    p = converging_sheets(d_max=3.0, length=180.0)
    left = np.array([[-90.0, 0.0], [-90.0, 3.0]])
    right = np.array([[90.0, 0.0]])
    assert p.evaluate_sheet(0, left)[0] > 0.99
    assert p.evaluate_sheet(1, left)[1] > 0.99
    assert p.evaluate_sheet(1, right)[0] > 0.99  # sheet 1 reaches (90, 0) too


def test_local_separation_cells_schema():
    cells = local_separation_cells("converging", d_values=(0.5, 1.0, 2.0))
    assert len(cells) == 3
    for d, ph in cells:
        assert isinstance(ph, Phantom)
        assert len(ph.sheets) == 2
        # sub-phantom sheets are locally ~d apart at their midpoint
        m0 = 0.5 * (np.asarray(ph.sheets[0].p0) + np.asarray(ph.sheets[0].p1))
        dist = ph.sheets[1].distance(m0[None, :])[0]
        assert abs(dist - d) < 0.3 * d + 0.05
    cells_x = local_separation_cells("crossing", d_values=(1.0,))
    assert len(cells_x) == 1
