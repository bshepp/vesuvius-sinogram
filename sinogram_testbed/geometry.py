"""Grids, parallel-beam geometry, and quadrature for the 2D testbed.

Conventions (spec): field domain [-n/2, n/2]^2 voxel units; arrays are
indexed [y, x]; Radon projection at (theta, r) integrates f along
p(s) = r*(cos t, sin t) + s*(-sin t, cos t).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    n: int = 256
    pitch: float = 1.0

    @property
    def half(self) -> float:
        return self.n * self.pitch / 2.0

    def node_coords(self) -> np.ndarray:
        return -self.half + (np.arange(self.n) + 0.5) * self.pitch

    def sample_points(self) -> np.ndarray:
        c = self.node_coords()
        xx, yy = np.meshgrid(c, c, indexing="xy")
        return np.stack([xx, yy], axis=-1)  # pts[i, j] = (x=c[j], y=c[i])


@dataclass(frozen=True)
class ParallelGeometry:
    n_angles: int = 500
    n_bins: int = 363
    r_max: float = 181.0

    @property
    def angles(self) -> np.ndarray:
        return np.linspace(0.0, np.pi, self.n_angles, endpoint=False)

    @property
    def bin_centers(self) -> np.ndarray:
        return np.linspace(-self.r_max, self.r_max, self.n_bins)

    @property
    def bin_pitch(self) -> float:
        return 2.0 * self.r_max / (self.n_bins - 1)


def gauss_legendre_line(
    r_max: float, pts_per_panel: int = 3, panel: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes/weights on [-r_max, r_max]."""
    n_panels = int(np.ceil(2.0 * r_max / panel))
    x, w = np.polynomial.legendre.leggauss(pts_per_panel)
    edges = np.linspace(-r_max, r_max, n_panels + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    half = 0.5 * np.diff(edges)
    s = (mid[:, None] + half[:, None] * x[None, :]).ravel()
    ws = (half[:, None] * w[None, :]).ravel()
    return s, ws


def ray_points(angle: float, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Points p = r*omega + s*omega_perp, shape (len(r), len(s), 2)."""
    omega = np.array([np.cos(angle), np.sin(angle)])
    perp = np.array([-np.sin(angle), np.cos(angle)])
    return (
        r[:, None, None] * omega[None, None, :]
        + s[None, :, None] * perp[None, None, :]
    )
