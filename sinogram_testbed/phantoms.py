"""Analytic two-sheet phantoms: centerline curves with Gaussian cross-profiles."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
DEFAULT_FWHM = 1.5
DEFAULT_LENGTH = 180.0


@dataclass(frozen=True)
class StraightSheet:
    p0: tuple[float, float]
    p1: tuple[float, float]
    amplitude: float = 1.0
    fwhm: float = DEFAULT_FWHM

    @property
    def sigma(self) -> float:
        return self.fwhm * FWHM_TO_SIGMA

    def distance(self, pts: np.ndarray) -> np.ndarray:
        a = np.asarray(self.p0, dtype=float)
        b = np.asarray(self.p1, dtype=float)
        ab = b - a
        t = np.clip(((pts - a) @ ab) / (ab @ ab), 0.0, 1.0)
        proj = a + t[..., None] * ab
        return np.linalg.norm(pts - proj, axis=-1)

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        d = self.distance(pts)
        return self.amplitude * np.exp(-(d**2) / (2.0 * self.sigma**2))


@dataclass(frozen=True)
class ArcSheet:
    center: tuple[float, float]
    radius: float
    theta0: float
    theta1: float  # theta1 > theta0, radians
    amplitude: float = 1.0
    fwhm: float = DEFAULT_FWHM

    @property
    def sigma(self) -> float:
        return self.fwhm * FWHM_TO_SIGMA

    def distance(self, pts: np.ndarray) -> np.ndarray:
        c = np.asarray(self.center, dtype=float)
        v = pts - c
        rho = np.linalg.norm(v, axis=-1)
        ang = (np.arctan2(v[..., 1], v[..., 0]) - self.theta0) % (2.0 * np.pi)
        on_arc = ang <= (self.theta1 - self.theta0)
        d_arc = np.abs(rho - self.radius)
        e0 = c + self.radius * np.array([np.cos(self.theta0), np.sin(self.theta0)])
        e1 = c + self.radius * np.array([np.cos(self.theta1), np.sin(self.theta1)])
        d_end = np.minimum(
            np.linalg.norm(pts - e0, axis=-1), np.linalg.norm(pts - e1, axis=-1)
        )
        return np.where(on_arc, d_arc, d_end)

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        d = self.distance(pts)
        return self.amplitude * np.exp(-(d**2) / (2.0 * self.sigma**2))


@dataclass(frozen=True)
class Phantom:
    name: str
    sheets: tuple
    params: dict = field(default_factory=dict)

    @property
    def fwhm(self) -> float:
        return self.sheets[0].fwhm

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        out = self.sheets[0].evaluate(pts)
        for s in self.sheets[1:]:
            out = out + s.evaluate(pts)
        return out

    def evaluate_sheet(self, i: int, pts: np.ndarray) -> np.ndarray:
        return self.sheets[i].evaluate(pts)

    def field(self):
        return self.evaluate

    def sheet_field(self, i: int):
        return lambda pts: self.evaluate_sheet(i, pts)


def parallel_sheets(d: float, length: float = DEFAULT_LENGTH, fwhm: float = DEFAULT_FWHM) -> Phantom:
    h = length / 2.0
    return Phantom(
        "parallel",
        (
            StraightSheet((-h, -d / 2.0), (h, -d / 2.0), fwhm=fwhm),
            StraightSheet((-h, d / 2.0), (h, d / 2.0), fwhm=fwhm),
        ),
        {"d": d, "length": length, "fwhm": fwhm},
    )


def arc_sheets(d: float, radius: float = 80.0, span_deg: float = 120.0, fwhm: float = DEFAULT_FWHM) -> Phantom:
    mid = np.pi / 2.0
    half = np.deg2rad(span_deg) / 2.0
    return Phantom(
        "arcs",
        (
            ArcSheet((0.0, 0.0), radius - d / 2.0, mid - half, mid + half, fwhm=fwhm),
            ArcSheet((0.0, 0.0), radius + d / 2.0, mid - half, mid + half, fwhm=fwhm),
        ),
        {"d": d, "radius": radius, "span_deg": span_deg, "fwhm": fwhm},
    )


def converging_sheets(d_max: float = 3.0, length: float = DEFAULT_LENGTH, fwhm: float = DEFAULT_FWHM) -> Phantom:
    h = length / 2.0
    return Phantom(
        "converging",
        (
            StraightSheet((-h, 0.0), (h, 0.0), fwhm=fwhm),
            StraightSheet((-h, d_max), (h, 0.0), fwhm=fwhm),
        ),
        {"d_max": d_max, "length": length, "fwhm": fwhm},
    )


def crossing_sheets(angle_deg: float = 2.0, length: float = DEFAULT_LENGTH, fwhm: float = DEFAULT_FWHM) -> Phantom:
    h = length / 2.0
    t = np.tan(np.deg2rad(angle_deg) / 2.0)
    return Phantom(
        "crossing",
        (
            StraightSheet((-h, -h * t), (h, h * t), fwhm=fwhm),
            StraightSheet((-h, h * t), (h, -h * t), fwhm=fwhm),
        ),
        {"angle_deg": angle_deg, "length": length, "fwhm": fwhm},
    )


def local_separation_cells(
    kind: str,
    d_values: tuple,
    length: float = DEFAULT_LENGTH,
    fwhm: float = DEFAULT_FWHM,
) -> list:
    """Constant-local-separation segment-pair sub-phantoms of the varying-
    separation geometries. Each cell is a short (length/6) segment pair,
    centered at origin, whose perpendicular separation midpoint equals d.
    'converging': segments tilt toward each other at the converging phantom's
    slope; 'crossing': symmetric ±slope about the local midline."""
    seg = length / 6.0
    cells = []
    for d in d_values:
        if kind == "converging":
            slope = d / length  # descending sheet's dy/dx from converging_sheets
            s0 = StraightSheet((-seg / 2.0, 0.0), (seg / 2.0, 0.0), fwhm=fwhm)
            s1 = StraightSheet(
                (-seg / 2.0, d + slope * seg / 2.0),
                (seg / 2.0, d - slope * seg / 2.0),
                fwhm=fwhm,
            )
            name = "converging"
        elif kind == "crossing":
            slope = d / length
            s0 = StraightSheet(
                (-seg / 2.0, -d / 2.0 - slope * seg / 2.0),
                (seg / 2.0, -d / 2.0 + slope * seg / 2.0),
                fwhm=fwhm,
            )
            s1 = StraightSheet(
                (-seg / 2.0, d / 2.0 + slope * seg / 2.0),
                (seg / 2.0, d / 2.0 - slope * seg / 2.0),
                fwhm=fwhm,
            )
            name = "crossing"
        else:
            raise ValueError(f"unknown kind: {kind}")
        cells.append((d, Phantom(name, (s0, s1), {"d": d, "fwhm": fwhm})))
    return cells
