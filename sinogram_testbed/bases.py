"""Continuous basis representations fitted to voxel-pitch samples.

All bases are linear operators on the samples (spec requirement); the
benchmark relies on this to superpose per-sheet contributions exactly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from .geometry import Grid, ParallelGeometry
from .projector import (
    gaussian_chord_footprint,
    project_centers_1d,
    quadrature_project,
    wendland_chord_footprint,
)


class FittedField(ABC):
    @abstractmethod
    def evaluate(self, pts: np.ndarray) -> np.ndarray: ...

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        return self.evaluate(pts)


class Basis(ABC):
    name: str

    @abstractmethod
    def fit(self, samples: np.ndarray, grid: Grid) -> FittedField: ...

    def project(
        self, fitted: FittedField, geometry: ParallelGeometry, pts_per_panel: int = 3
    ) -> np.ndarray:
        return quadrature_project(fitted.evaluate, geometry, pts_per_panel)


class _MapCoordField(FittedField):
    def __init__(self, coeffs: np.ndarray, grid: Grid, order: int):
        self.coeffs = coeffs
        self.grid = grid
        self.order = order

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        idx = (pts + self.grid.half) / self.grid.pitch - 0.5
        coords = np.stack([idx[..., 1].ravel(), idx[..., 0].ravel()])  # row=y
        out = ndi.map_coordinates(
            self.coeffs, coords, order=self.order, mode="mirror", prefilter=False
        )
        # "mirror" is right for the spline's edge coefficients but not outside the grid:
        # there it repeats the sheets, and rays of a detector wider than the grid would
        # integrate those copies. The field is zero outside, as it is for the RBF bases.
        inside = np.all(np.abs(pts) <= self.grid.half, axis=-1)
        return np.where(inside, out.reshape(pts.shape[:-1]), 0.0)


class BilinearBasis(Basis):
    name = "bilinear"

    def fit(self, samples: np.ndarray, grid: Grid) -> FittedField:
        return _MapCoordField(np.asarray(samples, dtype=float), grid, order=1)


class BicubicBSplineBasis(Basis):
    name = "bicubic"

    def fit(self, samples: np.ndarray, grid: Grid) -> FittedField:
        coeffs = ndi.spline_filter(
            np.asarray(samples, dtype=float), order=3, mode="mirror"
        )
        return _MapCoordField(coeffs, grid, order=3)


# Cull fitted coefficients below this relative magnitude before evaluation
# and projection. 1e-6 sits ~30x above the CG solver's observed coefficient
# noise floor (rtol=1e-8 leaves ~3e-8-relative noise in far-field
# coefficients, which never decay to exact zero for a truncated-kernel
# collocation solve), while the induced field error (< ~5e-5 relative)
# stays far below every metric tolerance in this package.
CULL_REL_THRESHOLD = 1e-6


def grid_kernel_matrix(grid: Grid, kernel, radius: float) -> sp.csr_matrix:
    """Sparse collocation matrix K[i, j] = kernel(|node_i - node_j|).

    Nodes lie on a regular grid, so the matrix is assembled per integer
    index offset (no KDTree needed): each offset (di, dj) within the
    truncation radius contributes one constant diagonal band.
    """
    n = grid.n
    m = int(np.floor(radius / grid.pitch))
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []
    for di in range(-m, m + 1):
        for dj in range(-m, m + 1):
            dist = np.hypot(di, dj) * grid.pitch
            if dist > radius:
                continue
            v = float(kernel(np.array([dist]))[0])
            if v == 0.0:
                continue
            r0, r1 = max(0, -di), min(n, n - di)
            c0, c1 = max(0, -dj), min(n, n - dj)
            rows.append(idx[r0:r1, c0:c1].ravel())
            cols.append(idx[r0 + di : r1 + di, c0 + dj : c1 + dj].ravel())
            vals.append(np.full((r1 - r0) * (c1 - c0), v))
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n * n, n * n),
    )


class RBFField(FittedField):
    def __init__(self, centers, coeffs, kernel, support, converged):
        mag = np.abs(coeffs)
        keep = mag > CULL_REL_THRESHOLD * max(mag.max(), 1e-300)
        self.centers = centers[keep]
        self.coeffs = coeffs[keep]
        self.kernel = kernel
        self.support = support
        self.converged = converged
        self._tree = cKDTree(self.centers)

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        flat = np.ascontiguousarray(pts.reshape(-1, 2))
        m = cKDTree(flat).sparse_distance_matrix(
            self._tree, self.support, output_type="coo_matrix"
        )
        out = np.zeros(len(flat))
        np.add.at(out, m.row, self.kernel(m.data) * self.coeffs[m.col])
        return out.reshape(pts.shape[:-1])


class _RBFBasisBase(Basis):
    def __init__(self, reg: float = 1e-8):
        self.reg = reg

    def kernel(self, r: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def support(self) -> float:
        raise NotImplementedError

    def fit(self, samples: np.ndarray, grid: Grid) -> RBFField:
        K = self._kernel_matrix(grid)
        A = K + self.reg * sp.identity(K.shape[0], format="csr")
        precond = sp.diags(1.0 / A.diagonal())
        c, info = cg(A, np.asarray(samples, dtype=float).ravel(),
                     rtol=1e-8, maxiter=500, M=precond)
        centers = grid.sample_points().reshape(-1, 2)
        return RBFField(centers, c, self.kernel, self.support, converged=(info == 0))

    def _kernel_matrix(self, grid: Grid) -> sp.csr_matrix:
        cache = getattr(self, "_K_cache", None)
        if cache is None or cache[0] != (grid.n, grid.pitch):
            self._K_cache = (
                (grid.n, grid.pitch),
                grid_kernel_matrix(grid, self.kernel, self.support),
            )
        return self._K_cache[1]


class GaussianRBFBasis(_RBFBasisBase):
    def __init__(self, width: float, cutoff: float = 4.0, reg: float = 1e-8):
        super().__init__(reg)
        self.width = width
        self.cutoff = cutoff
        self.name = f"gauss_rbf_w{width:g}"

    def kernel(self, r: np.ndarray) -> np.ndarray:
        return np.exp(-np.asarray(r) ** 2 / (2.0 * self.width**2))

    @property
    def support(self) -> float:
        return self.cutoff * self.width

    def project(self, fitted, geometry, pts_per_panel: int = 3):
        fp, ext = gaussian_chord_footprint(self.width)
        return project_centers_1d(fitted.centers, fitted.coeffs, fp, ext, geometry)


class WendlandRBFBasis(_RBFBasisBase):
    """Wendland C2 kernel: (1 - r/rho)^4 (4 r/rho + 1) on [0, rho]."""

    def __init__(self, radius: float = 2.5, reg: float = 1e-8):
        super().__init__(reg)
        self.radius = radius
        self.name = f"wendland_r{radius:g}"

    def kernel(self, r: np.ndarray) -> np.ndarray:
        q = np.asarray(r, dtype=float) / self.radius
        out = np.where(q < 1.0, (1.0 - q) ** 4 * (4.0 * q + 1.0), 0.0)
        return out

    @property
    def support(self) -> float:
        return self.radius

    def project(self, fitted, geometry, pts_per_panel: int = 3):
        fp, ext = wendland_chord_footprint(self.radius)
        return project_centers_1d(fitted.centers, fitted.coeffs, fp, ext, geometry)
