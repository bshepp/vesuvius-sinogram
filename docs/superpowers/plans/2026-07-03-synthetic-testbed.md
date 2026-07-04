# Synthetic Touching-Sheet Testbed Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the 2D synthetic testbed that measures, per continuous basis function, how well two closely spaced sheets remain distinguishable in sinogram space as a function of sheet separation (spec: `docs/superpowers/specs/2026-07-03-synthetic-testbed-design.md`).

**Architecture:** Analytic phantoms (sheets = centerline + Gaussian cross-profile) are forward-projected two ways: a composite Gauss–Legendre quadrature projector for arbitrary continuous fields (ground truth, grid-interpolation bases), and exact closed-form/footprint projectors for RBF bases (a fitted RBF sinogram is a sum of per-center kernel chord integrals). Metrics compare basis sinograms to ground truth; an experiment runner sweeps phantoms × bases × separations and emits CSV + figures + report.

**Tech Stack:** Python 3.13, numpy, scipy, scikit-image (cross-checks + FBP metric), matplotlib, pytest. No new dependencies.

## Global Constraints

- Field domain `[-128, 128]²` voxel units; grid `N = 256`, pitch 1.0, nodes at half-integer centers (−127.5 … 127.5). Arrays indexed `[y, x]`.
- Radon convention: `p(θ, r) = ∫ f(r·(cosθ, sinθ) + s·(−sinθ, cosθ)) ds`; angles in `[0, π)`, detector bins `linspace(-181, 181, 363)` (pitch exactly 1.0).
- Geometry defaults 500 angles; the benchmark profile runs 250 angles for budget (recorded in results header; spec amended in Task 6).
- Quadrature: composite Gauss–Legendre, 1-voxel panels, 3 points per panel default (spec floor: ≥ 2 per voxel).
- Sheets: amplitude 1.0, FWHM 1.5 voxels (σ = FWHM/(2√(2 ln 2))), length 180.
- Named metric constants: `SEPARABILITY_KAPPA = 1.0`, `DIP_RATIO = 0.8`, `RESOLVE_FRACTION = 0.8`, `PEAK_WINDOW_FWHM = 2.0`.
- Every sinogram/metric output passes `np.isfinite` checks; violations raise `FloatingPointError`.
- All bases are linear in the grid samples; a test asserts it for each.
- No rasterization in any measurement path: fields are evaluated/projected as continuous functions only.
- TDD throughout; commit after every task; messages `feat:`/`test:`/`chore:` style, each ending with the `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>` trailer.

## File Structure

```
sinogram_testbed/
  __init__.py       # empty package marker
  geometry.py       # Grid, ParallelGeometry, GL quadrature, ray points
  phantoms.py       # StraightSheet, ArcSheet, Phantom, factories, local-cell derivations
  bases.py          # Basis ABC + Bilinear, BicubicBSpline, GaussianRBF, Wendland
  projector.py      # quadrature projector, Gaussian-ridge oracle, analytic RBF
                    # projectors, Wendland footprint table, Poisson noise knob
  metrics.py        # separability, resolvability, SIR, fidelity, HF retention, FBP
  experiments.py    # BenchmarkConfig, run_cell, run_benchmark, CSV/figures/report
run_benchmark.py    # CLI entry point
tests/              # one test module per package module
```

---

### Task 1: Package scaffold and geometry module

**Files:**
- Create: `sinogram_testbed/__init__.py`, `sinogram_testbed/geometry.py`
- Test: `tests/test_geometry.py`
- Modify: `requirements.txt` (v1 reality: comment out astra/torch lines into a "later phases" section; add pytest)
- Modify: `.gitignore` (add `results/`)

**Interfaces:**
- Produces: `Grid(n=256, pitch=1.0)` with `.half: float`, `.node_coords() -> (n,)`, `.sample_points() -> (n, n, 2)` (`[y, x]` order, point = `(x=c[j], y=c[i])`).
- Produces: `ParallelGeometry(n_angles=500, n_bins=363, r_max=181.0)` with `.angles -> (n_angles,)`, `.bin_centers -> (n_bins,)`.
- Produces: `gauss_legendre_line(r_max, pts_per_panel=3, panel=1.0) -> (s, w)` 1D nodes/weights over `[-r_max, r_max]`.
- Produces: `ray_points(angle: float, r: (nr,), s: (ns,)) -> (nr, ns, 2)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_geometry.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_geometry.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'sinogram_testbed'`

- [ ] **Step 3: Write the implementation**

Create empty `sinogram_testbed/__init__.py`, then:

```python
# sinogram_testbed/geometry.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_geometry.py -v`
Expected: 5 passed

- [ ] **Step 5: Update requirements.txt and .gitignore**

Replace `requirements.txt` content with:

```
# Core (v1 testbed)
numpy>=1.24.0
scipy>=1.10.0
scikit-image>=0.21.0
matplotlib>=3.7.0
pytest>=8.0.0

# Later phases (real-data / learned pipeline; not needed for v1)
# torch>=2.1.0
# astra-toolbox>=2.1.0
# torchradon  # alternative GPU projector - install from source if needed
# tifffile>=2023.7.0
# imagecodecs>=2023.7.0
# tensorboard>=2.14.0
```

Append to `.gitignore`:

```
results/
```

Verify matplotlib and pytest are installed: `python -c "import matplotlib, pytest, skimage; print('ok')"` — if missing: `pip install matplotlib pytest`.

- [ ] **Step 6: Commit**

```bash
git add sinogram_testbed/ tests/ requirements.txt .gitignore
git commit -m "feat: testbed package scaffold with grid/geometry/quadrature"
```

### Task 2: Phantoms

**Files:**
- Create: `sinogram_testbed/phantoms.py`
- Test: `tests/test_phantoms.py`

**Interfaces:**
- Consumes: nothing from other modules (pure numpy).
- Produces: `StraightSheet(p0, p1, amplitude=1.0, fwhm=1.5)` and `ArcSheet(center, radius, theta0, theta1, amplitude=1.0, fwhm=1.5)`, each with `.sigma: float`, `.distance(pts: (...,2)) -> (...)`, `.evaluate(pts) -> (...)`.
- Produces: `Phantom(name, sheets, params)` with `.evaluate(pts)`, `.evaluate_sheet(i, pts)`, `.field() -> callable`, `.sheet_field(i) -> callable`, `.fwhm: float`.
- Produces factories: `parallel_sheets(d, length=180.0, fwhm=1.5)`, `arc_sheets(d, radius=80.0, span_deg=120.0, fwhm=1.5)`, `converging_sheets(d_max=3.0, length=180.0, fwhm=1.5)`, `crossing_sheets(angle_deg=2.0, length=180.0, fwhm=1.5)`.
- Produces: `local_separation_cells(kind, d_values, length=180.0, fwhm=1.5) -> list[tuple[float, Phantom]]` — segment-pair sub-phantoms of the converging/crossing geometries at (approximately) constant local separation, so all geometries report through one `(geometry, separation)` schema.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_phantoms.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_phantoms.py -v`
Expected: FAIL — `ModuleNotFoundError` / `ImportError` on `sinogram_testbed.phantoms`

- [ ] **Step 3: Write the implementation**

```python
# sinogram_testbed/phantoms.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_phantoms.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add sinogram_testbed/phantoms.py tests/test_phantoms.py
git commit -m "feat: analytic two-sheet phantoms with four geometries"
```

### Task 3: Quadrature projector, Gaussian-ridge oracle, noise knob

**Files:**
- Create: `sinogram_testbed/projector.py`
- Test: `tests/test_projector.py`

**Interfaces:**
- Consumes: `ParallelGeometry`, `gauss_legendre_line`, `ray_points` from `sinogram_testbed.geometry`; `parallel_sheets` from `sinogram_testbed.phantoms`.
- Produces: `quadrature_project(field, geometry, pts_per_panel=3) -> (n_angles, n_bins)` — `field` is any callable mapping `(..., 2)` points to values.
- Produces: `gaussian_ridge_line_integral(ray_angle, ridge_dir, amplitude, sigma) -> float` (closed-form oracle; raises `ValueError` when the ray-ridge crossing sine < `ORACLE_MIN_SIN = 0.087` ≈ sin 5°).
- Produces: `check_quadrature_convergence(field, geometry, angle_indices, tol=1e-4, pts_per_panel=3) -> float` (max relative disagreement vs doubled order; raises `FloatingPointError` above tol).
- Produces: `apply_poisson_noise(sino, i0, rng) -> (n_angles, n_bins)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_projector.py
import numpy as np
import pytest
from sinogram_testbed.geometry import ParallelGeometry
from sinogram_testbed.phantoms import StraightSheet, parallel_sheets
from sinogram_testbed.projector import (
    apply_poisson_noise,
    check_quadrature_convergence,
    gaussian_ridge_line_integral,
    quadrature_project,
)

GEO = ParallelGeometry(n_angles=12, n_bins=41, r_max=20.0)


def test_projection_matches_gaussian_ridge_oracle():
    # long horizontal sheet through origin; central rays behave as infinite ridge
    sheet = StraightSheet(p0=(-90.0, 0.0), p1=(90.0, 0.0), amplitude=1.0, fwhm=1.5)
    # r_max generous so the quadrature s-range covers the ridge crossing
    # with wide margin (truncation error must stay below the 1e-4 tolerance)
    geo = ParallelGeometry(n_angles=7, n_bins=61, r_max=30.0)
    sino = quadrature_project(sheet.evaluate, geo)
    u = np.array([1.0, 0.0])
    for k, th in enumerate(geo.angles):
        if abs(np.cos(th)) < 0.35:  # skip near-tangent angles (finite length)
            continue
        expected = gaussian_ridge_line_integral(th, u, 1.0, sheet.sigma)
        # central bins r in [-2, 2]: crossing point x = r/cos(th) stays
        # far from the sheet endpoints, so the ridge behaves as infinite
        assert np.allclose(sino[k, 28:33], expected, rtol=1e-4)


def test_oracle_validity_region():
    with pytest.raises(ValueError):
        gaussian_ridge_line_integral(np.pi / 2, np.array([0.0, 1.0]), 1.0, 0.6)


def test_projection_symmetric_phantom():
    sino = quadrature_project(parallel_sheets(d=2.0).evaluate, GEO)
    assert sino.shape == (12, 41)
    assert np.all(np.isfinite(sino))
    # phantom symmetric under (x,y) -> (-x,-y): p(theta, r) == p(theta, -r)
    assert np.allclose(sino, sino[:, ::-1], atol=1e-8)


def test_projection_raises_on_nonfinite_field():
    def bad(pts):
        return np.full(pts.shape[:-1], np.nan)

    with pytest.raises(FloatingPointError):
        quadrature_project(bad, GEO)


def test_convergence_check_passes_for_smooth_field():
    err = check_quadrature_convergence(
        parallel_sheets(d=2.0).evaluate, GEO, angle_indices=[0, 6], tol=1e-4
    )
    assert err < 1e-4


def test_poisson_noise_deterministic_and_unbiased():
    sino = np.full((4, 8), 0.5)
    rng1 = np.random.default_rng(0)
    rng2 = np.random.default_rng(0)
    n1 = apply_poisson_noise(sino, i0=1e6, rng=rng1)
    n2 = apply_poisson_noise(sino, i0=1e6, rng=rng2)
    assert np.array_equal(n1, n2)
    assert abs(n1.mean() - 0.5) < 5e-3  # high photon count: nearly unbiased
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_projector.py -v`
Expected: FAIL — `ImportError` on `sinogram_testbed.projector`

- [ ] **Step 3: Write the implementation**

```python
# sinogram_testbed/projector.py
"""Forward projection of continuous fields; oracle and noise utilities.

The quadrature projector never rasterizes: it evaluates the continuous
field at Gauss-Legendre nodes along each ray (spec 'Approach decision').
"""
from __future__ import annotations

import numpy as np

from .geometry import ParallelGeometry, gauss_legendre_line, ray_points

ORACLE_MIN_SIN = 0.087  # sin(5 deg): closed form diverges near tangency


def quadrature_project(
    field, geometry: ParallelGeometry, pts_per_panel: int = 3
) -> np.ndarray:
    s, w = gauss_legendre_line(geometry.r_max, pts_per_panel)
    sino = np.empty((geometry.n_angles, geometry.n_bins))
    for k, th in enumerate(geometry.angles):
        pts = ray_points(th, geometry.bin_centers, s)
        sino[k] = field(pts) @ w
    if not np.all(np.isfinite(sino)):
        raise FloatingPointError("non-finite values in projected sinogram")
    return sino


def gaussian_ridge_line_integral(
    ray_angle: float, ridge_dir: np.ndarray, amplitude: float, sigma: float
) -> float:
    """Line integral of an infinite Gaussian ridge crossed by any ray.

    Independent of detector coordinate: integral = A*sqrt(2*pi)*sigma/|sin(phi)|
    with phi the ray/ridge crossing angle. Valid only away from tangency
    (|sin phi| >= ORACLE_MIN_SIN) and, for finite sheets, for rays crossing
    far (>~5 sigma) from the endpoints - callers must ensure the latter.
    """
    ray_dir = np.array([-np.sin(ray_angle), np.cos(ray_angle)])
    u = np.asarray(ridge_dir, dtype=float)
    u = u / np.linalg.norm(u)
    sin_phi = abs(ray_dir[0] * u[1] - ray_dir[1] * u[0])
    if sin_phi < ORACLE_MIN_SIN:
        raise ValueError(
            f"ray/ridge crossing sine {sin_phi:.4f} below validity floor"
        )
    return amplitude * np.sqrt(2.0 * np.pi) * sigma / sin_phi


def check_quadrature_convergence(
    field,
    geometry: ParallelGeometry,
    angle_indices,
    tol: float = 1e-4,
    pts_per_panel: int = 3,
) -> float:
    """Re-integrate selected angles at doubled order; return max rel. diff."""
    s1, w1 = gauss_legendre_line(geometry.r_max, pts_per_panel)
    s2, w2 = gauss_legendre_line(geometry.r_max, 2 * pts_per_panel)
    worst = 0.0
    for k in angle_indices:
        th = geometry.angles[k]
        p1 = field(ray_points(th, geometry.bin_centers, s1)) @ w1
        p2 = field(ray_points(th, geometry.bin_centers, s2)) @ w2
        scale = max(np.max(np.abs(p2)), 1e-30)
        worst = max(worst, float(np.max(np.abs(p1 - p2)) / scale))
    if worst > tol:
        raise FloatingPointError(
            f"quadrature not converged: rel diff {worst:.2e} > tol {tol:.2e}"
        )
    return worst


def apply_poisson_noise(sino: np.ndarray, i0: float, rng: np.random.Generator) -> np.ndarray:
    """Transmission Poisson noise: I ~ Poisson(i0*exp(-p)); p' = -ln(I/i0)."""
    counts = rng.poisson(i0 * np.exp(-sino)).astype(float)
    counts = np.maximum(counts, 1.0)  # avoid log(0) on zero-count bins
    noisy = -np.log(counts / i0)
    if not np.all(np.isfinite(noisy)):
        raise FloatingPointError("non-finite values in noisy sinogram")
    return noisy
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_projector.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add sinogram_testbed/projector.py tests/test_projector.py
git commit -m "feat: quadrature projector with closed-form oracle and noise knob"
```

---

### Task 4: Grid-interpolation bases (bilinear, bicubic B-spline)

**Files:**
- Create: `sinogram_testbed/bases.py`
- Test: `tests/test_bases.py`

**Interfaces:**
- Consumes: `Grid` from `sinogram_testbed.geometry`; `quadrature_project` from `sinogram_testbed.projector`.
- Produces: abstract `Basis` with `name: str`, `fit(samples: (n, n), grid: Grid) -> FittedField`, and `project(fitted, geometry, pts_per_panel=3) -> sinogram` (base implementation delegates to `quadrature_project(fitted.evaluate, ...)`; RBF subclasses override in Task 6).
- Produces: `FittedField` objects that are callable: `fitted(pts) == fitted.evaluate(pts)`.
- Produces: `BilinearBasis()` (`name="bilinear"`), `BicubicBSplineBasis()` (`name="bicubic"`).
- Point→index convention (used by all grid bases): `index = (coord + grid.half)/grid.pitch − 0.5`, `map_coordinates` row = y, col = x, `mode="mirror"`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_bases.py
import numpy as np
from sinogram_testbed.geometry import Grid, ParallelGeometry
from sinogram_testbed.bases import BicubicBSplineBasis, BilinearBasis

GRID = Grid(n=64, pitch=1.0)


def _sample(fn):
    pts = GRID.sample_points()
    return fn(pts[..., 0], pts[..., 1])


def test_bilinear_reproduces_bilinear_fields():
    samples = _sample(lambda x, y: 2.0 + 0.5 * x - 0.25 * y + 0.01 * x * y)
    f = BilinearBasis().fit(samples, GRID)
    pts = np.array([[0.3, -1.7], [10.25, 5.5], [-20.0, 13.75]])
    expected = 2.0 + 0.5 * pts[:, 0] - 0.25 * pts[:, 1] + 0.01 * pts[:, 0] * pts[:, 1]
    assert np.allclose(f(pts), expected, rtol=1e-12)


def test_bilinear_interpolates_samples_at_nodes():
    rng = np.random.default_rng(1)
    samples = rng.normal(size=(64, 64))
    f = BilinearBasis().fit(samples, GRID)
    pts = GRID.sample_points().reshape(-1, 2)
    assert np.allclose(f(pts).reshape(64, 64), samples, atol=1e-12)


def test_bicubic_reproduces_cubic_polynomials_interior():
    samples = _sample(lambda x, y: 0.001 * x**3 - 0.002 * y**3 + 0.01 * x * y)
    f = BicubicBSplineBasis().fit(samples, GRID)
    # interior points only (mirror boundary distorts edges)
    pts = np.array([[0.4, 0.9], [-5.3, 7.1], [12.6, -9.9]])
    expected = 0.001 * pts[:, 0] ** 3 - 0.002 * pts[:, 1] ** 3 + 0.01 * pts[:, 0] * pts[:, 1]
    assert np.allclose(f(pts), expected, rtol=1e-6, atol=1e-8)


def test_bicubic_interpolates_samples_at_nodes():
    rng = np.random.default_rng(2)
    samples = rng.normal(size=(64, 64))
    f = BicubicBSplineBasis().fit(samples, GRID)
    pts = GRID.sample_points().reshape(-1, 2)
    inner = f(pts).reshape(64, 64)[4:-4, 4:-4]
    assert np.allclose(inner, samples[4:-4, 4:-4], atol=1e-8)


def test_linearity_of_grid_bases():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(64, 64)), rng.normal(size=(64, 64))
    pts = rng.uniform(-25, 25, size=(200, 2))
    for basis in (BilinearBasis(), BicubicBSplineBasis()):
        lhs = basis.fit(2.0 * a + 3.0 * b, GRID)(pts)
        rhs = 2.0 * basis.fit(a, GRID)(pts) + 3.0 * basis.fit(b, GRID)(pts)
        assert np.allclose(lhs, rhs, atol=1e-10), basis.name


def test_default_project_uses_quadrature():
    samples = _sample(lambda x, y: np.exp(-(x**2 + y**2) / 50.0))
    basis = BilinearBasis()
    f = basis.fit(samples, GRID)
    geo = ParallelGeometry(n_angles=4, n_bins=11, r_max=30.0)
    sino = basis.project(f, geo)
    assert sino.shape == (4, 11)
    assert np.all(np.isfinite(sino)) and sino.max() > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_bases.py -v`
Expected: FAIL — `ImportError` on `sinogram_testbed.bases`

- [ ] **Step 3: Write the implementation**

```python
# sinogram_testbed/bases.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_bases.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add sinogram_testbed/bases.py tests/test_bases.py
git commit -m "feat: basis protocol with bilinear and bicubic B-spline bases"
```

### Task 5: RBF bases (Gaussian and Wendland) with sparse collocation fit

**Files:**
- Modify: `sinogram_testbed/bases.py` (append)
- Test: `tests/test_rbf_bases.py`

**Interfaces:**
- Consumes: `Grid` from geometry; `Basis`, `FittedField` from Task 4.
- Produces: `GaussianRBFBasis(width: float, cutoff: float = 4.0, reg: float = 1e-8)` — `name = f"gauss_rbf_w{width:g}"`; kernel `exp(-r²/(2·width²))` truncated at `cutoff·width`.
- Produces: `WendlandRBFBasis(radius: float = 2.5, reg: float = 1e-8)` — `name = f"wendland_r{radius:g}"`; kernel `(1 - r/ρ)⁴·(4r/ρ + 1)` for `r ≤ ρ`, else 0.
- Produces: both `fit()` return an `RBFField` with attributes `centers: (m, 2)` (active only), `coeffs: (m,)`, `kernel: callable(r)`, `support: float`, `converged: bool`, and `evaluate(pts)`. Active-center culling threshold: `|c| > 1e-12 · max|c|`.
- Produces: module-level `grid_kernel_matrix(grid: Grid, kernel, radius) -> scipy.sparse.csr_matrix` (cacheable by caller — depends only on grid and kernel, not on the phantom).
- CG solve: `scipy.sparse.linalg.cg(K + reg·I, samples.ravel(), rtol=1e-8, maxiter=500, M=Jacobi)`; `converged = (info == 0)` — unconverged fits are flagged, not fatal (spec: Error handling).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_rbf_bases.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_rbf_bases.py -v`
Expected: FAIL — `ImportError: cannot import name 'GaussianRBFBasis'`

- [ ] **Step 3: Write the implementation (append to `sinogram_testbed/bases.py`)**

Add imports at the top of the file: `import scipy.sparse as sp` and `from scipy.sparse.linalg import cg` and `from scipy.spatial import cKDTree`. Then append:

```python
CULL_REL_THRESHOLD = 1e-12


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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_rbf_bases.py tests/test_bases.py -v`
Expected: 12 passed (new module plus no regression in Task 4 tests)

- [ ] **Step 5: Commit**

```bash
git add sinogram_testbed/bases.py tests/test_rbf_bases.py
git commit -m "feat: Gaussian and Wendland RBF bases with sparse collocation fit"
```

---

### Task 6: Analytic RBF projectors and spec amendment

**Files:**
- Modify: `sinogram_testbed/projector.py` (append)
- Modify: `sinogram_testbed/bases.py` (override `project` on the two RBF classes)
- Modify: `docs/superpowers/specs/2026-07-03-synthetic-testbed-design.md` (amendment section)
- Test: `tests/test_rbf_projectors.py`

**Interfaces:**
- Consumes: `RBFField` (`centers`, `coeffs`), `ParallelGeometry`, `quadrature_project`.
- Produces: `project_centers_1d(centers, coeffs, footprint, half_extent, geometry) -> (n_angles, n_bins)` — shared engine: per angle, project centers onto the detector axis (`t = centers @ ω`) and accumulate `coeffs · footprint(|r − t|)` into bins within `half_extent` of each center.
- Produces: `gaussian_chord_footprint(sigma) -> (callable, half_extent)` where `footprint(d) = sqrt(2π)·σ·exp(−d²/(2σ²))`, `half_extent = 4σ`. Exact: the chord integral of an isotropic Gaussian depends only on the center-to-line distance.
- Produces: `wendland_chord_footprint(radius, n_tab=2048, gl_pts=64) -> (callable, half_extent)` — tabulated chord integrals `F(d) = ∫ φ(√(d² + s²)) ds`, linear interpolation, `half_extent = radius`.
- Produces: `GaussianRBFBasis.project` / `WendlandRBFBasis.project` overrides that call the analytic engine (exact, no quadrature).

**Rationale (spec amendment, add verbatim to the spec's "Approach decision" section):**

> **Amendment (2026-07-03, planning):** For the RBF bases the sinogram is
> computed exactly without quadrature: a fitted RBF field is a weighted sum
> of radial kernels, and a radial kernel's line integral depends only on the
> center-to-ray distance (closed form for the Gaussian; one-time tabulated
> chord integral for Wendland). This is still continuous mathematics — no
> rasterization — roughly 100× faster than quadrature, and doubles as an
> independent oracle for the quadrature projector (both paths must agree on
> the same fitted field; asserted in tests). Benchmark runs use a 250-angle
> profile (geometry default remains 500); all run parameters are recorded in
> the results header.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_rbf_projectors.py
import numpy as np
from sinogram_testbed.geometry import Grid, ParallelGeometry
from sinogram_testbed.bases import GaussianRBFBasis, WendlandRBFBasis
from sinogram_testbed.phantoms import parallel_sheets
from sinogram_testbed.projector import (
    gaussian_chord_footprint,
    project_centers_1d,
    quadrature_project,
    wendland_chord_footprint,
)

GRID = Grid(n=64, pitch=1.0)
GEO = ParallelGeometry(n_angles=16, n_bins=65, r_max=32.0)


def _fitted(basis):
    pts = GRID.sample_points()
    samples = parallel_sheets(d=2.0, length=40.0).evaluate(pts)
    return basis.fit(samples, GRID)


def test_gaussian_footprint_closed_form():
    fp, ext = gaussian_chord_footprint(sigma=0.8)
    assert np.isclose(fp(np.array([0.0]))[0], np.sqrt(2 * np.pi) * 0.8)
    assert np.isclose(ext, 3.2)


def test_wendland_footprint_matches_direct_quadrature():
    fp, ext = wendland_chord_footprint(radius=2.5)
    basis = WendlandRBFBasis(radius=2.5)
    # direct high-order quadrature of the chord integral at a few distances
    x, w = np.polynomial.legendre.leggauss(200)
    for d in (0.0, 0.7, 1.9, 2.4):
        smax = np.sqrt(2.5**2 - d**2)
        direct = smax * np.sum(w * basis.kernel(np.hypot(d, smax * x)))
        assert np.isclose(fp(np.array([d]))[0], direct, rtol=1e-6, atol=1e-8)
    assert fp(np.array([2.6]))[0] == 0.0  # beyond support


def test_analytic_gaussian_projection_matches_quadrature():
    basis = GaussianRBFBasis(width=1.0)
    f = _fitted(basis)
    analytic = basis.project(f, GEO)
    quad = quadrature_project(f.evaluate, GEO)
    scale = np.max(np.abs(quad))
    assert np.max(np.abs(analytic - quad)) / scale < 1e-3


def test_analytic_wendland_projection_matches_quadrature():
    basis = WendlandRBFBasis(radius=2.5)
    f = _fitted(basis)
    analytic = basis.project(f, GEO)
    quad = quadrature_project(f.evaluate, GEO)
    scale = np.max(np.abs(quad))
    assert np.max(np.abs(analytic - quad)) / scale < 1e-3


def test_project_centers_engine_single_center():
    fp, ext = gaussian_chord_footprint(sigma=1.0)
    sino = project_centers_1d(
        np.array([[3.0, 0.0]]), np.array([2.0]), fp, ext, GEO
    )
    # at theta=0 (omega=(1,0)) the center projects to t=3.0
    k = 0
    r = GEO.bin_centers
    expected = 2.0 * fp(np.abs(r - 3.0)) * (np.abs(r - 3.0) <= ext)
    assert np.allclose(sino[k], expected, atol=1e-12)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_rbf_projectors.py -v`
Expected: FAIL — `ImportError: cannot import name 'project_centers_1d'`

- [ ] **Step 3: Write the implementation (append to `sinogram_testbed/projector.py`)**

```python
def project_centers_1d(centers, coeffs, footprint, half_extent, geometry):
    """Exact sinogram of a sum of radial kernels via 1D center projection.

    For each angle, t_j = centers . omega; each center deposits
    coeff_j * footprint(|r - t_j|) into detector bins within half_extent.
    """
    bins = geometry.bin_centers
    pitch = geometry.bin_pitch
    h = int(np.ceil(half_extent / pitch))
    offsets = np.arange(-h, h + 1)
    sino = np.zeros((geometry.n_angles, geometry.n_bins))
    for k, th in enumerate(geometry.angles):
        omega = np.array([np.cos(th), np.sin(th)])
        t = centers @ omega
        i0 = np.rint((t - bins[0]) / pitch).astype(int)
        idx = i0[:, None] + offsets[None, :]
        valid = (idx >= 0) & (idx < geometry.n_bins)
        idx_c = np.clip(idx, 0, geometry.n_bins - 1)
        d = np.abs(bins[idx_c] - t[:, None])
        contrib = coeffs[:, None] * footprint(d) * ((d <= half_extent) & valid)
        np.add.at(sino[k], idx_c.ravel(), contrib.ravel())
    if not np.all(np.isfinite(sino)):
        raise FloatingPointError("non-finite values in analytic RBF sinogram")
    return sino


def gaussian_chord_footprint(sigma: float):
    const = np.sqrt(2.0 * np.pi) * sigma

    def footprint(d: np.ndarray) -> np.ndarray:
        return const * np.exp(-np.asarray(d) ** 2 / (2.0 * sigma**2))

    return footprint, 4.0 * sigma


def wendland_chord_footprint(radius: float, n_tab: int = 2048, gl_pts: int = 64):
    """Tabulated chord integral F(d) = ∫ phi(sqrt(d^2+s^2)) ds of Wendland C2."""

    def phi(r):
        q = np.asarray(r, dtype=float) / radius
        return np.where(q < 1.0, (1.0 - q) ** 4 * (4.0 * q + 1.0), 0.0)

    d_tab = np.linspace(0.0, radius, n_tab)
    x, w = np.polynomial.legendre.leggauss(gl_pts)
    smax = np.sqrt(np.maximum(radius**2 - d_tab**2, 0.0))
    # chord is symmetric: integrate s in [-smax, smax] via GL on [-1, 1]
    rr = np.hypot(d_tab[:, None], smax[:, None] * x[None, :])
    f_tab = smax * np.sum(w[None, :] * phi(rr), axis=1)

    def footprint(d: np.ndarray) -> np.ndarray:
        d = np.asarray(d, dtype=float)
        out = np.interp(d, d_tab, f_tab, right=0.0)
        return np.where(d <= radius, out, 0.0)

    return footprint, radius
```

Then add the `project` overrides in `sinogram_testbed/bases.py` (import at top: `from .projector import gaussian_chord_footprint, project_centers_1d, wendland_chord_footprint`):

```python
# inside GaussianRBFBasis:
    def project(self, fitted, geometry, pts_per_panel: int = 3):
        fp, ext = gaussian_chord_footprint(self.width)
        return project_centers_1d(fitted.centers, fitted.coeffs, fp, ext, geometry)

# inside WendlandRBFBasis:
    def project(self, fitted, geometry, pts_per_panel: int = 3):
        fp, ext = wendland_chord_footprint(self.radius)
        return project_centers_1d(fitted.centers, fitted.coeffs, fp, ext, geometry)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/ -v`
Expected: all tests pass (Tasks 1–6)

- [ ] **Step 5: Add the amendment block quoted above to the end of the spec's "Approach decision" section**

- [ ] **Step 6: Commit**

```bash
git add sinogram_testbed/ tests/test_rbf_projectors.py docs/superpowers/specs/
git commit -m "feat: exact analytic RBF projectors; spec amendment"
```

### Task 7: Metrics

**Files:**
- Create: `sinogram_testbed/metrics.py`
- Test: `tests/test_metrics.py`
- Modify: `docs/superpowers/specs/2026-07-03-synthetic-testbed-design.md` (one-line addition to the Task 6 amendment block: *"FBP for the reconstruction-fidelity metric is implemented in-package (ramp filter + backprojection matched to our conventions) instead of `skimage.iradon`, whose image-axis conventions differ from ours; the forward cross-check against scikit-image remains."*)

**Interfaces:**
- Consumes: `ParallelGeometry`, `Grid`; sinograms as `(n_angles, n_bins)` arrays; `Phantom` for FBP truth.
- Produces (all in `sinogram_testbed/metrics.py`):
  - Constants `SEPARABILITY_KAPPA = 1.0`, `DIP_RATIO = 0.8`, `RESOLVE_FRACTION = 0.8`, `PEAK_WINDOW_FWHM = 2.0`.
  - `peak_stats(profile: (n_bins,), bins) -> (r_peak: float, width: float)` — parabolic-refined argmax; width = bin count above half max × pitch.
  - `separability(gt_sheet_sinos: list[2 sinograms], bins) -> (mask: (n_angles,) bool, windows: (n_angles, 2))` — separable iff per-sheet GT peak separation ≥ `SEPARABILITY_KAPPA · max(width0, width1)`; window = `[min(r) − max_w, max(r) + max_w]`. (Widths are *measured* per angle from the exact per-sheet sinograms, so inclination broadening is handled automatically — this refines the spec's static `Δr ≥ FWHM` criterion and reduces to it at tangency.)
  - `two_peak_resolved(profile, bins, window) -> bool` — `scipy.signal.find_peaks` within window; the valley between the two tallest peaks must be ≤ `DIP_RATIO ×` the lower of the two.
  - `resolvability_fraction(total_sino, sep_mask, windows, bins) -> float` — fraction of separable angles resolved (`nan` if no separable angles).
  - `sir_db(sheet_sinos: list[2], gt_sheet_sinos, sep_mask, bins, fwhm) -> (float, float)` — per sheet i, median over separable angles of `10·log10(E_i / E_j)` within `± PEAK_WINDOW_FWHM·fwhm` of sheet i's GT peak.
  - `fidelity(basis_sino, gt_sino) -> (rel_l2, rel_linf)`.
  - `hf_retention(basis_sino, gt_sino, d, pitch) -> float` — band-energy ratio over detector frequencies `[1/(4d), min(1/(2d), 0.98·f_nyq)]`; `nan` when the band is empty (d ≲ 0.5 voxel at unit detector pitch — documented limitation; SIR/L2 cover that regime).
  - `fbp_reconstruct(sino, geometry, grid) -> (n, n)` and `fbp_rmse(basis_sino, phantom, grid, geometry) -> (rmse, max_err)` — in-package ramp-filter FBP matched to our conventions.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_metrics.py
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
    for d in (1.0, 2.0, 3.0):
        _, sheets, _ = _gt(d)
        mask, _ = separability(sheets, GEO.bin_centers)
        s0, s1 = sir_db(sheets, sheets, mask, GEO.bin_centers, fwhm=1.5)
        sirs.append(s0)
    assert sirs[0] < sirs[1] < sirs[2]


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: FAIL — `ImportError` on `sinogram_testbed.metrics`

- [ ] **Step 3: Write the implementation**

```python
# sinogram_testbed/metrics.py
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
    filtered = np.fft.irfft(
        np.fft.rfft(sino, axis=1) * np.abs(freqs), n=geometry.n_bins, axis=1
    ) / pitch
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: 8 passed

- [ ] **Step 5: Append the FBP note to the spec amendment block, then commit**

```bash
git add sinogram_testbed/metrics.py tests/test_metrics.py docs/superpowers/specs/
git commit -m "feat: sinogram discriminability and fidelity metrics"
```

### Task 8: Experiment runner, report, and CLI

**Files:**
- Create: `sinogram_testbed/experiments.py`, `run_benchmark.py`
- Test: `tests/test_experiments.py`

**Interfaces:**
- Consumes: everything above — factories + `local_separation_cells` (Task 2), bases (Tasks 4–6), `quadrature_project`, `check_quadrature_convergence`, `apply_poisson_noise` (Task 3), metrics (Task 7).
- Produces: `BenchmarkConfig` dataclass — fields and defaults exactly:
  `grid_n=256, pitch=1.0, n_angles=250, n_bins=363, r_max=181.0, separations=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), gauss_widths=(0.5, 0.75, 1.0, 1.5), wendland_radius=2.5, pts_per_panel=3, fwhm=1.5, noise_i0=None, seed=0, geometries=("parallel", "arcs", "converging", "crossing"), fbp_metric=True`.
- Produces: `make_bases(cfg) -> list[Basis]`, `iter_cells(cfg) -> list[tuple[str, float, Phantom]]`, `run_cell(geometry_name, d, phantom, bases, cfg) -> list[dict]`, `run_benchmark(cfg, outdir: str) -> pathlib.Path` (returns the results directory; writes `results.csv`, `report.md`, `fig_*.png`).
- CSV row schema (one row per geometry × separation × representation, representation `"ground_truth"` first): `geometry, separation, basis, resolvability_fraction, n_separable, sir_db_s0, sir_db_s1, rel_l2, rel_linf, hf_retention, fbp_rmse, fbp_max, fit_converged`.
- `d_min` (computed in the report): smallest separation whose `resolvability_fraction ≥ RESOLVE_FRACTION`, per basis per constant-separation geometry.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_experiments.py
import csv
from pathlib import Path

import numpy as np
from sinogram_testbed.experiments import BenchmarkConfig, iter_cells, run_benchmark


def _tiny_config():
    return BenchmarkConfig(
        grid_n=64,
        n_angles=24,
        n_bins=97,
        r_max=48.0,
        separations=(1.0, 3.0),
        gauss_widths=(1.0,),
        geometries=("parallel",),
        fbp_metric=False,
    )


def test_iter_cells_covers_all_geometries():
    cfg = BenchmarkConfig(separations=(1.0, 2.0))
    cells = iter_cells(cfg)
    names = {c[0] for c in cells}
    assert names == {"parallel", "arcs", "converging", "crossing"}
    assert len(cells) == 4 * 2


def test_smoke_benchmark_end_to_end(tmp_path):
    outdir = run_benchmark(_tiny_config(), str(tmp_path / "results"))
    outdir = Path(outdir)
    assert (outdir / "report.md").exists()
    with open(outdir / "results.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    # 2 separations x (ground_truth + bilinear + bicubic + gauss_w1 + wendland)
    assert len(rows) == 2 * 5
    bases = {r["basis"] for r in rows}
    assert {"ground_truth", "bilinear", "bicubic", "gauss_rbf_w1", "wendland_r2.5"} <= bases
    for r in rows:
        assert np.isfinite(float(r["rel_l2"]))
        frac = float(r["resolvability_fraction"])
        assert np.isnan(frac) or 0.0 <= frac <= 1.0
    # ground truth is its own reference
    gt = [r for r in rows if r["basis"] == "ground_truth"]
    assert all(float(r["rel_l2"]) == 0.0 for r in gt)
    # report contains the d_min table marker
    assert "d_min" in (outdir / "report.md").read_text(encoding="utf-8")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_experiments.py -v`
Expected: FAIL — `ImportError` on `sinogram_testbed.experiments`

- [ ] **Step 3: Write the implementation**

```python
# sinogram_testbed/experiments.py
"""Benchmark sweep: phantoms x bases x separations -> CSV + figures + report."""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .bases import (
    BicubicBSplineBasis,
    BilinearBasis,
    GaussianRBFBasis,
    WendlandRBFBasis,
)
from .geometry import Grid, ParallelGeometry
from .metrics import (
    RESOLVE_FRACTION,
    fbp_rmse,
    fidelity,
    hf_retention,
    resolvability_fraction,
    separability,
    sir_db,
)
from .phantoms import arc_sheets, local_separation_cells, parallel_sheets
from .projector import (
    apply_poisson_noise,
    check_quadrature_convergence,
    quadrature_project,
)


@dataclass(frozen=True)
class BenchmarkConfig:
    grid_n: int = 256
    pitch: float = 1.0
    n_angles: int = 250
    n_bins: int = 363
    r_max: float = 181.0
    separations: tuple = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    gauss_widths: tuple = (0.5, 0.75, 1.0, 1.5)
    wendland_radius: float = 2.5
    pts_per_panel: int = 3
    fwhm: float = 1.5
    noise_i0: float | None = None
    seed: int = 0
    geometries: tuple = ("parallel", "arcs", "converging", "crossing")
    fbp_metric: bool = True

    def geometry(self) -> ParallelGeometry:
        return ParallelGeometry(self.n_angles, self.n_bins, self.r_max)

    def grid(self) -> Grid:
        return Grid(self.grid_n, self.pitch)


def make_bases(cfg: BenchmarkConfig) -> list:
    bases = [BilinearBasis(), BicubicBSplineBasis()]
    bases += [GaussianRBFBasis(w) for w in cfg.gauss_widths]
    bases.append(WendlandRBFBasis(cfg.wendland_radius))
    return bases


def iter_cells(cfg: BenchmarkConfig) -> list:
    cells = []
    for name in cfg.geometries:
        if name == "parallel":
            cells += [(name, d, parallel_sheets(d, fwhm=cfg.fwhm)) for d in cfg.separations]
        elif name == "arcs":
            cells += [(name, d, arc_sheets(d, fwhm=cfg.fwhm)) for d in cfg.separations]
        elif name in ("converging", "crossing"):
            cells += [
                (name, d, ph)
                for d, ph in local_separation_cells(name, cfg.separations, fwhm=cfg.fwhm)
            ]
        else:
            raise ValueError(f"unknown geometry: {name}")
    return cells


def _metrics_row(
    geometry_name, d, basis_name, total, sheets, gt_total, gt_sheets,
    sep_mask, windows, cfg, phantom, converged,
):
    bins = cfg.geometry().bin_centers
    frac = resolvability_fraction(total, sep_mask, windows, bins)
    s0, s1 = sir_db(sheets, gt_sheets, sep_mask, bins, cfg.fwhm)
    l2, linf = fidelity(total, gt_total)
    hf = hf_retention(total, gt_total, d, cfg.geometry().bin_pitch)
    if cfg.fbp_metric:
        rmse, mx = fbp_rmse(total, phantom, cfg.grid(), cfg.geometry())
    else:
        rmse, mx = float("nan"), float("nan")
    return {
        "geometry": geometry_name,
        "separation": d,
        "basis": basis_name,
        "resolvability_fraction": frac,
        "n_separable": int(sep_mask.sum()),
        "sir_db_s0": s0,
        "sir_db_s1": s1,
        "rel_l2": l2,
        "rel_linf": linf,
        "hf_retention": hf,
        "fbp_rmse": rmse,
        "fbp_max": mx,
        "fit_converged": converged,
    }


def run_cell(geometry_name, d, phantom, bases, cfg: BenchmarkConfig) -> list:
    geo = cfg.geometry()
    grid = cfg.grid()
    check_quadrature_convergence(
        phantom.evaluate, geo, angle_indices=[0, geo.n_angles // 2],
        pts_per_panel=cfg.pts_per_panel,
    )
    gt_sheets = [
        quadrature_project(phantom.sheet_field(i), geo, cfg.pts_per_panel)
        for i in (0, 1)
    ]
    gt_total = gt_sheets[0] + gt_sheets[1]
    if cfg.noise_i0 is not None:
        rng = np.random.default_rng(cfg.seed)
        gt_total = apply_poisson_noise(gt_total, cfg.noise_i0, rng)
    sep_mask, windows = separability(gt_sheets, geo.bin_centers)

    rows = [
        _metrics_row(
            geometry_name, d, "ground_truth", gt_total, gt_sheets,
            gt_total, gt_sheets, sep_mask, windows, cfg, phantom, True,
        )
    ]
    pts = grid.sample_points()
    sheet_samples = [phantom.evaluate_sheet(i, pts) for i in (0, 1)]
    for basis in bases:
        fitted = [basis.fit(s, grid) for s in sheet_samples]
        b_sheets = [
            basis.project(f, geo, cfg.pts_per_panel) for f in fitted
        ]
        b_total = b_sheets[0] + b_sheets[1]  # exact by basis linearity
        converged = all(getattr(f, "converged", True) for f in fitted)
        rows.append(
            _metrics_row(
                geometry_name, d, basis.name, b_total, b_sheets,
                gt_total, gt_sheets, sep_mask, windows, cfg, phantom, converged,
            )
        )
    return rows


def _d_min_table(rows) -> list:
    """Per (constant-separation geometry, basis): smallest d with
    resolvability_fraction >= RESOLVE_FRACTION."""
    out = []
    keys = sorted({(r["geometry"], r["basis"]) for r in rows})
    for geom, basis in keys:
        cand = sorted(
            (r["separation"], r["resolvability_fraction"])
            for r in rows
            if r["geometry"] == geom and r["basis"] == basis
        )
        d_min = next(
            (d for d, f in cand if np.isfinite(f) and f >= RESOLVE_FRACTION),
            float("nan"),
        )
        out.append({"geometry": geom, "basis": basis, "d_min": d_min})
    return out


def _figures(rows, outdir: Path):
    geoms = sorted({r["geometry"] for r in rows})
    for geom in geoms:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bases = sorted({r["basis"] for r in rows if r["geometry"] == geom})
        for b in bases:
            pts = sorted(
                (r["separation"], r["resolvability_fraction"])
                for r in rows
                if r["geometry"] == geom and r["basis"] == b
            )
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=b)
        ax.axhline(RESOLVE_FRACTION, ls="--", c="gray", lw=0.8)
        ax.set_xlabel("sheet separation (voxels)")
        ax.set_ylabel("resolvability fraction")
        ax.set_title(f"{geom}: two-peak resolvability vs separation")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / f"fig_resolvability_{geom}.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for b in bases:
            pts = sorted(
                (r["separation"], r["sir_db_s0"])
                for r in rows
                if r["geometry"] == geom and r["basis"] == b
            )
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=b)
        ax.set_xlabel("sheet separation (voxels)")
        ax.set_ylabel("SIR (dB), sheet 0, median over separable angles")
        ax.set_title(f"{geom}: signal-to-interference vs separation")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / f"fig_sir_{geom}.png", dpi=150)
        plt.close(fig)


def _dmin_figure(dmin, outdir: Path):
    bases = sorted({r["basis"] for r in dmin})
    geoms = sorted({r["geometry"] for r in dmin})
    x = np.arange(len(bases))
    width = 0.8 / len(geoms)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for gi, geom in enumerate(geoms):
        vals = [
            next(
                (r["d_min"] for r in dmin
                 if r["basis"] == b and r["geometry"] == geom),
                float("nan"),
            )
            for b in bases
        ]
        ax.bar(x + gi * width, vals, width, label=geom)
    ax.set_xticks(x + 0.4 - width / 2)
    ax.set_xticklabels(bases, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("d_min (voxels)")
    ax.set_title("minimum resolvable separation by basis")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig_dmin_bar.png", dpi=150)
    plt.close(fig)


def _example_profile_figure(cfg, bases, outdir: Path, d: float = 1.5):
    """GT vs basis detector profiles at exact tangency (theta = pi/2)."""
    if "parallel" not in cfg.geometries:
        return
    geo_t = ParallelGeometry(n_angles=2, n_bins=cfg.n_bins, r_max=cfg.r_max)
    # angles = [0, pi/2]; row 1 is the tangency view
    ph = parallel_sheets(d, fwhm=cfg.fwhm)
    grid = cfg.grid()
    samples = ph.evaluate(grid.sample_points())
    gt = quadrature_project(ph.evaluate, geo_t, cfg.pts_per_panel)[1]
    bins = geo_t.bin_centers
    zoom = np.abs(bins) <= 8.0
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(bins[zoom], gt[zoom], "k-", lw=2, label="ground truth")
    for basis in bases:
        fitted = basis.fit(samples, grid)
        prof = basis.project(fitted, geo_t, cfg.pts_per_panel)[1]
        ax.plot(bins[zoom], prof[zoom], lw=1, label=basis.name)
    ax.set_xlabel("detector position r (voxels)")
    ax.set_ylabel("line integral")
    ax.set_title(f"parallel sheets d={d}: tangency profile (theta = 90 deg)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig_example_profile.png", dpi=150)
    plt.close(fig)


def run_benchmark(cfg: BenchmarkConfig, outdir: str) -> Path:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    bases = make_bases(cfg)
    rows = []
    cells = iter_cells(cfg)
    for i, (name, d, phantom) in enumerate(cells):
        rows += run_cell(name, d, phantom, bases, cfg)
        print(f"[{i + 1}/{len(cells)}] {name} d={d}", flush=True)

    fieldnames = list(rows[0].keys())
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    dmin = _d_min_table(rows)
    _figures(rows, out)
    _dmin_figure(dmin, out)
    _example_profile_figure(cfg, bases, out)  # reuse instances (RBF K cache)

    lines = ["# Sinogram testbed benchmark report", "", "## Parameters", ""]
    lines += [f"- `{k}`: `{v}`" for k, v in asdict(cfg).items()]
    lines += ["", "## d_min (smallest separation with resolvability fraction "
              f">= {RESOLVE_FRACTION})", "", "| geometry | basis | d_min (voxels) |",
              "|---|---|---|"]
    lines += [f"| {r['geometry']} | {r['basis']} | {r['d_min']} |" for r in dmin]
    lines += ["", "## Figures", ""]
    lines += [f"![{p.name}]({p.name})" for p in sorted(out.glob("fig_*.png"))]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return out
```

```python
# run_benchmark.py
"""CLI entry point for the synthetic touching-sheet benchmark."""
import argparse

from sinogram_testbed.experiments import BenchmarkConfig, run_benchmark


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/benchmark")
    ap.add_argument("--fast", action="store_true",
                    help="reduced-scale smoke profile (~1 min)")
    ap.add_argument("--angles", type=int, default=None)
    args = ap.parse_args()
    if args.fast:
        cfg = BenchmarkConfig(
            grid_n=128, n_angles=60, n_bins=183, r_max=91.0,
            separations=(0.5, 1.0, 2.0, 3.0), gauss_widths=(1.0,),
            fbp_metric=False,
        )
    else:
        cfg = BenchmarkConfig()
    if args.angles is not None:
        cfg = BenchmarkConfig(**{**cfg.__dict__, "n_angles": args.angles})
    out = run_benchmark(cfg, args.out)
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
```

Note: `--fast` uses sheets of default length 180 on a 128-grid (`r_max=91`), so sheet ends extend past the field of view; that is acceptable for a smoke profile — the oracle-checked physics all lives near tangency in the center. `dataclass(frozen=True)` means the `--angles` override rebuilds the config via `BenchmarkConfig(**{**cfg.__dict__, ...})`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_experiments.py -v`
Expected: 2 passed (the smoke test takes ~1–2 minutes)

- [ ] **Step 5: Run the CLI smoke profile**

Run: `python run_benchmark.py --fast --out results/smoke`
Expected: progress lines `[k/16] ...`, then `results written to results\smoke`; `results/smoke/report.md` contains a populated d_min table.

- [ ] **Step 6: Commit**

```bash
git add sinogram_testbed/experiments.py run_benchmark.py tests/test_experiments.py
git commit -m "feat: benchmark runner with CSV, figures, and report"
```

### Task 9: Independent cross-check against scikit-image radon

**Files:**
- Test: `tests/test_skimage_crosscheck.py` (test-only task; no production code expected — if the test exposes a projector bug, fix it in `sinogram_testbed/projector.py` under this task)

**Interfaces:**
- Consumes: `quadrature_project`, `ParallelGeometry`, `parallel_sheets`.
- Spec requirement: quadrature projector vs `skimage.transform.radon` on an 8× supersampled smooth phantom, relative L2 error < 2%.

- [ ] **Step 1: Write the test**

```python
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
    assert rel_l2 < 0.02, f"cross-check rel L2 {rel_l2:.4f}"
```

Convention note for the implementer: `skimage.transform.radon` integrates image
intensity along columns after rotation; with `circle=False` the detector length
is the padded diagonal and the rotation center is the pixel `(n//2, n//2)`.
Multiplying the pixel-sum by the pixel pitch (`1/sub`) converts a sum to a line
integral. If the assertion fails with a *shifted* profile (large error, shape
matches), the detector index origin differs by half a pixel or the angle sign
is flipped — check `r` (try `(np.arange(n_det) - (n_det - 1) / 2) / sub`) and
`th = np.deg2rad(-td)` before touching the projector; the quadrature projector
itself is already oracle-verified by Task 3.

- [ ] **Step 2: Run the test**

Run: `python -m pytest tests/test_skimage_crosscheck.py -v`
Expected: PASS. If it fails, adjust the skimage convention mapping per the note above (test-side), or — only if the mismatch survives correct alignment — investigate the projector.

- [ ] **Step 3: Commit**

```bash
git add tests/test_skimage_crosscheck.py
git commit -m "test: cross-check quadrature projector against skimage radon"
```

---

### Task 10: Full benchmark run and results

**Files:**
- Modify: `README.md` (Status section: one sentence noting the testbed exists and how to run it)
- Create (generated, gitignored): `results/full/…`
- Create: `docs/benchmark-2026-07-XX.md` (copy of the generated report, committed; substitute the actual date)

**Interfaces:**
- Consumes: `run_benchmark.py` CLI from Task 8.

- [ ] **Step 1: Run the full test suite**

Run: `python -m pytest tests/ -v`
Expected: all tests pass (Tasks 1–9).

- [ ] **Step 2: Run the full benchmark**

Run: `python run_benchmark.py --out results/full`
Expected: 28 progress lines (4 geometries × 7 separations); wall clock under 1 hour (spec success criterion 2). If it exceeds the budget, rerun with `--angles 150` and record the deviation in the report copy.

- [ ] **Step 3: Sanity-check the results**

Open `results/full/report.md` and verify, recording each in the commit message if violated:
- Ground truth `d_min` ≤ every basis `d_min` per geometry (no basis can beat the field it was sampled from).
- Ground truth `d_min` for parallel sheets lands near the profile-overlap limit (~1.5–2 voxels for FWHM 1.5 — two Gaussian profiles need roughly their FWHM of spacing to show a 20% dip). Sub-voxel rows legitimately resolve only via SIR/L2/HF metrics, not two-peak `d_min` — this is expected, not a bug.
- `fit_converged` is `True` everywhere; if any RBF cell is `False`, note width and cell.
- `rel_l2` for `ground_truth` rows is 0; bases rank plausibly (bilinear worst or near-worst at small separations).

- [ ] **Step 4: Copy the report into docs and update README**

```bash
cp results/full/report.md docs/benchmark-$(date +%Y-%m-%d).md
```

Append to the README Status paragraph: `Phase-1 synthetic testbed implemented in `sinogram_testbed/` — run `python run_benchmark.py`; latest results in `docs/`.`

- [ ] **Step 5: Commit**

```bash
git add README.md docs/
git commit -m "docs: full benchmark results for basis-function discriminability"
```

---

## Verification checklist (end of plan)

- `python -m pytest tests/ -v` — all green.
- `python run_benchmark.py --fast --out results/smoke` — completes in ~1–2 min with populated report.
- Full sweep report committed under `docs/`, with the d_min ranking answering the spec's question: which continuous representation preserves inter-sheet discriminability best at sub-voxel separations.






