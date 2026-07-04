# tests/test_skimage_crosscheck.py
import numpy as np
from skimage.transform import radon

from sinogram_testbed.geometry import gauss_legendre_line, ray_points
from sinogram_testbed.phantoms import parallel_sheets


def test_quadrature_matches_skimage_on_supersampled_grid():
    # smooth phantom (wide sheets) rasterized at 8x; sub-pixel content negligible
    ph = parallel_sheets(d=6.0, length=40.0, fwhm=4.0)
    sub = 8
    n_img = 64 * sub  # covers [-32, 32] at pitch 1/8
    c = -32.0 + (np.arange(n_img) + 0.5) / sub
    xx, yy = np.meshgrid(c, c, indexing="xy")
    img = ph.evaluate(np.stack([xx, yy], axis=-1))

    theta_deg = np.array([0.0, 30.0, 60.0, 85.0, 90.0, 95.0, 120.0])
    sk = radon(img, theta=theta_deg, circle=False) / sub  # integral: sum * pitch

    # skimage detector coords: (index - n_det//2) * pitch, pitch = 1/sub
    n_det = sk.shape[0]
    r = (np.arange(n_det) - n_det // 2) / sub

    err_num, err_den = 0.0, 0.0
    s, w = gauss_legendre_line(r_max=46.0, pts_per_panel=3)
    for j, td in enumerate(theta_deg):
        th = np.deg2rad(td)
        ours = ph.evaluate(ray_points(th, r, s)) @ w
        err_num += float(np.sum((ours - sk[:, j]) ** 2))
        err_den += float(np.sum(sk[:, j] ** 2))
    rel_l2 = np.sqrt(err_num / err_den)
    # Observed aggregate rel L2 ~0.015 (margin is thinner than it looks:
    # the 90-degree axis-aligned angle alone measures ~0.022 and is diluted
    # by the better-behaved oblique angles). If this starts failing after a
    # phantom/quadrature/skimage change, check per-angle errors first.
    assert rel_l2 < 0.02, f"cross-check rel L2 {rel_l2:.4f}"
