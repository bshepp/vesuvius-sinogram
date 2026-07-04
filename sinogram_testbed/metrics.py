"""Discriminability and fidelity metrics on sinograms (spec 'metrics.py')."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .geometry import Grid, ParallelGeometry

SEPARABILITY_KAPPA = 1.0
DIP_RATIO = 0.8
RESOLVE_FRACTION = 0.8
PEAK_WINDOW_FWHM = 2.0


def peak_stats(profile: np.ndarray, bins: np.ndarray) -> tuple[float, float]:
    p = np.asarray(profile, dtype=float)
    pitch = bins[1] - bins[0]
    i = int(np.argmax(p))
    delta = 0.0
    if 0 < i < len(p) - 1:
        denom = p[i - 1] - 2.0 * p[i] + p[i + 1]
        if denom < 0:
            delta = 0.5 * (p[i - 1] - p[i + 1]) / denom
    r_peak = bins[i] + delta * pitch
    width = float(np.count_nonzero(p >= 0.5 * p[i]) * pitch)
    return float(r_peak), width


def separability(gt_sheet_sinos, bins) -> tuple[np.ndarray, np.ndarray]:
    s0, s1 = gt_sheet_sinos
    n_angles = s0.shape[0]
    mask = np.zeros(n_angles, dtype=bool)
    windows = np.zeros((n_angles, 2))
    for k in range(n_angles):
        r0, w0 = peak_stats(s0[k], bins)
        r1, w1 = peak_stats(s1[k], bins)
        w = max(w0, w1)
        mask[k] = abs(r0 - r1) >= SEPARABILITY_KAPPA * w
        windows[k] = (min(r0, r1) - w, max(r0, r1) + w)
    return mask, windows


def two_peak_resolved(profile, bins, window) -> bool:
    lo = int(np.searchsorted(bins, window[0]))
    hi = int(np.searchsorted(bins, window[1], side="right"))
    seg = np.asarray(profile[lo:hi], dtype=float)
    if seg.size < 5:
        return False
    peaks, props = find_peaks(seg, height=0.0)
    if len(peaks) < 2:
        return False
    order = np.argsort(props["peak_heights"])[::-1][:2]
    p_a, p_b = sorted(peaks[order])
    h_low = min(seg[p_a], seg[p_b])
    valley = seg[p_a : p_b + 1].min()
    return bool(valley <= DIP_RATIO * h_low)


def resolvability_fraction(total_sino, sep_mask, windows, bins) -> float:
    idx = np.flatnonzero(sep_mask)
    if idx.size == 0:
        return float("nan")
    hits = sum(
        two_peak_resolved(total_sino[k], bins, windows[k]) for k in idx
    )
    return hits / idx.size


def sir_db(sheet_sinos, gt_sheet_sinos, sep_mask, bins, fwhm) -> tuple[float, float]:
    idx = np.flatnonzero(sep_mask)
    half = PEAK_WINDOW_FWHM * fwhm
    out = []
    for i in (0, 1):
        j = 1 - i
        vals = []
        for k in idx:
            r_i, _ = peak_stats(gt_sheet_sinos[i][k], bins)
            win = (np.abs(bins - r_i) <= half)
            e_i = float(np.sum(sheet_sinos[i][k, win] ** 2))
            e_j = float(np.sum(sheet_sinos[j][k, win] ** 2))
            if e_i > 0 and e_j > 0:
                vals.append(10.0 * np.log10(e_i / e_j))
        out.append(float(np.median(vals)) if vals else float("nan"))
    return out[0], out[1]


def fidelity(basis_sino, gt_sino) -> tuple[float, float]:
    diff = basis_sino - gt_sino
    l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(gt_sino), 1e-300))
    linf = float(np.max(np.abs(diff)) / max(np.max(np.abs(gt_sino)), 1e-300))
    return l2, linf


def hf_retention(basis_sino, gt_sino, d: float, pitch: float) -> float:
    f = np.fft.rfftfreq(basis_sino.shape[1], pitch)
    f_nyq = 0.5 / pitch
    band = (f >= 1.0 / (4.0 * d)) & (f <= min(1.0 / (2.0 * d), 0.98 * f_nyq))
    if not band.any():
        return float("nan")
    b = np.abs(np.fft.rfft(basis_sino, axis=1))[:, band]
    g = np.abs(np.fft.rfft(gt_sino, axis=1))[:, band]
    denom = float(np.sum(g**2))
    return float(np.sum(b**2) / denom) if denom > 0 else float("nan")


def fbp_reconstruct(sino, geometry: ParallelGeometry, grid: Grid) -> np.ndarray:
    """Ramp-filter FBP matched to this package's conventions."""
    pitch = geometry.bin_pitch
    freqs = np.fft.rfftfreq(geometry.n_bins, pitch)
    # |freqs| from rfftfreq already carries the 1/pitch scale, and the
    # continuous-FT pitch factors cancel against irfft's 1/N -- an extra
    # division by pitch here would double-count it.
    filtered = np.fft.irfft(
        np.fft.rfft(sino, axis=1) * np.abs(freqs), n=geometry.n_bins, axis=1
    )
    pts = grid.sample_points()
    rec = np.zeros((grid.n, grid.n))
    for k, th in enumerate(geometry.angles):
        r = pts[..., 0] * np.cos(th) + pts[..., 1] * np.sin(th)
        rec += np.interp(r, geometry.bin_centers, filtered[k])
    rec *= np.pi / geometry.n_angles
    if not np.all(np.isfinite(rec)):
        raise FloatingPointError("non-finite values in FBP reconstruction")
    return rec


def fbp_rmse(basis_sino, phantom, grid: Grid, geometry: ParallelGeometry):
    rec = fbp_reconstruct(basis_sino, geometry, grid)
    truth = phantom.evaluate(grid.sample_points())
    err = rec - truth
    return float(np.sqrt(np.mean(err**2))), float(np.max(np.abs(err)))
