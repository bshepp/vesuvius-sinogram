"""Continuous basis representations fitted to voxel-pitch samples.

All bases are linear operators on the samples (spec requirement); the
benchmark relies on this to superpose per-sheet contributions exactly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import scipy.ndimage as ndi

from .geometry import Grid, ParallelGeometry
from .projector import quadrature_project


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
        return out.reshape(pts.shape[:-1])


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
