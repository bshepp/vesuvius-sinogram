import numpy as np
from sinogram_testbed.geometry import Grid, ParallelGeometry
from sinogram_testbed.phantoms import parallel_sheets
from sinogram_testbed.projector import quadrature_project
from sinogram_testbed.metrics import (
    fbp_reconstruct,
    fidelity,
    hf_retention,
    peak_stats,
    resolvability_fraction,
    separability,
    sir_db,
    two_peak_resolved,
)

GEO = ParallelGeometry(n_angles=60, n_bins=97, r_max=48.0)
GRID = Grid(n=64, pitch=1.0)


def _gauss(bins, mu, sigma, amp=1.0):
    return amp * np.exp(-((bins - mu) ** 2) / (2 * sigma**2))


def test_peak_stats_subbin_accuracy():
    bins = GEO.bin_centers
    r, w = peak_stats(_gauss(bins, mu=3.3, sigma=2.0), bins)
    assert abs(r - 3.3) < 0.05
    assert abs(w - 2 * np.sqrt(2 * np.log(2)) * 2.0) < 1.5  # ~FWHM, bin-quantized


def test_two_peak_resolved_cases():
    bins = GEO.bin_centers
    window = (-10.0, 10.0)
    wide = _gauss(bins, -3.0, 0.8) + _gauss(bins, 3.0, 0.8)
    narrow = _gauss(bins, -0.3, 0.8) + _gauss(bins, 0.3, 0.8)
    assert two_peak_resolved(wide, bins, window) is True
    assert two_peak_resolved(narrow, bins, window) is False


def _gt(d):
    ph = parallel_sheets(d=d, length=40.0)
    sheets = [quadrature_project(ph.sheet_field(i), GEO) for i in (0, 1)]
    return ph, sheets, sheets[0] + sheets[1]


def test_separability_only_near_tangency():
    _, sheets, _ = _gt(3.0)
    mask, windows = separability(sheets, GEO.bin_centers)
    assert mask.any()
    angles = GEO.angles[mask]
    assert np.all(np.abs(angles - np.pi / 2) < np.deg2rad(20))
    assert windows.shape == (60, 2)


def test_ground_truth_resolvability_wide_vs_touching():
    _, sheets, total = _gt(3.0)
    mask, windows = separability(sheets, GEO.bin_centers)
    frac = resolvability_fraction(total, mask, windows, GEO.bin_centers)
    assert frac >= 0.8
    _, sheets0, total0 = _gt(0.25)
    mask0, windows0 = separability(sheets0, GEO.bin_centers)
    frac0 = resolvability_fraction(total0, mask0, windows0, GEO.bin_centers)
    assert np.isnan(frac0) or frac0 < 0.2  # sub-profile separation cannot resolve


def test_sir_increases_with_separation():
    sirs = []
    # separations must exceed the separability gate (~FWHM-limited peak
    # widths); sub-FWHM d yields no separable angles and NaN SIR by design
    for d in (2.0, 3.0, 4.0):
        _, sheets, _ = _gt(d)
        mask, _ = separability(sheets, GEO.bin_centers)
        s0, s1 = sir_db(sheets, sheets, mask, GEO.bin_centers, fwhm=1.5)
        sirs.append(s0)
    assert sirs[0] < sirs[1] < sirs[2]


def test_sir_nan_when_no_separable_angles():
    _, sheets, _ = _gt(1.0)  # sub-FWHM separation: no separable angles
    mask, _ = separability(sheets, GEO.bin_centers)
    assert not mask.any()
    s0, s1 = sir_db(sheets, sheets, mask, GEO.bin_centers, fwhm=1.5)
    assert np.isnan(s0) and np.isnan(s1)


def test_fidelity_identity_and_scale():
    _, _, total = _gt(2.0)
    l2, linf = fidelity(total, total)
    assert l2 == 0.0 and linf == 0.0
    l2b, _ = fidelity(0.9 * total, total)
    assert abs(l2b - 0.1) < 1e-12


def test_hf_retention_identity_and_band_limits():
    _, _, total = _gt(2.0)
    assert np.isclose(hf_retention(total, total, d=2.0, pitch=1.0), 1.0)
    assert np.isnan(hf_retention(total, total, d=0.25, pitch=1.0))


def test_fbp_reconstructs_phantom():
    ph, _, total = _gt(3.0)
    rec = fbp_reconstruct(total, GEO, GRID)
    truth = ph.evaluate(GRID.sample_points())
    corr = np.corrcoef(rec.ravel(), truth.ravel())[0, 1]
    assert corr > 0.9
    # peak of reconstruction sits on the sheets, not elsewhere
    iy, ix = np.unravel_index(np.argmax(rec), rec.shape)
    assert truth[iy, ix] > 0.3 * truth.max()


def test_fbp_amplitude_invariant_to_detector_pitch():
    ph, _, total = _gt(3.0)
    fine = ParallelGeometry(n_angles=60, n_bins=193, r_max=48.0)  # pitch 0.5
    rec_coarse = fbp_reconstruct(total, GEO, GRID)
    rec_fine = fbp_reconstruct(quadrature_project(ph.evaluate, fine), fine, GRID)
    ratio = rec_fine.max() / rec_coarse.max()
    # halving detector pitch must not rescale the reconstruction: correct
    # behavior gives ~1.26 (band-limit recovery of the FWHM-1.5 peak),
    # while the removed 1/pitch double-normalization would give ~2.53
    assert 0.8 < ratio < 1.4
