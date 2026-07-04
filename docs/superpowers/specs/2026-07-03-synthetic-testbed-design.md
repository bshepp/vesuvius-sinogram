# Synthetic Touching-Sheet Testbed — Design

**Date:** 2026-07-03
**Status:** Approved (design discussion in session; user selected 2D-first, core-four bases)
**Source:** Implements §2 ("Continuous Basis Function Testing") of `vesuvius_pipeline_v3.md`

## Goal

Quantify, per continuous basis function, how well two closely spaced papyrus
sheets remain distinguishable in sinogram space after the density field is
sampled at voxel pitch and represented in that basis — as a function of sheet
separation, down to sub-voxel spacing. This selects the continuous
representation for the later sinogram-domain sheet-separation work before any
real projection data is needed.

Primary output per basis function: **minimum resolvable separation**
`d_min`, plus signal-to-interference and fidelity curves, emitted as CSV,
figures, and a markdown report.

## Scope

**In scope (v1):**
- 2D slices only. In parallel-beam geometry each horizontal slice is
  independent (z maps directly to the detector row), so 2D captures the
  discriminability physics exactly. Interfaces are written so a 3D extension
  slots in later.
- Four basis functions, all linear in the grid samples:
  bilinear (reconstruction baseline), bicubic B-spline, Gaussian RBF
  (variable width), Wendland C2 compactly supported RBF.
- Four phantom geometries: parallel sheets, converging sheets, crossing
  sheets, concentric arcs.
- A Poisson noise knob (default off) so resolvability can later be measured
  against a realistic noise floor.

**Out of scope (v1, deferred):**
- Full 3D projection.
- Thin-plate splines (global dense solve) and neural implicit
  representations (per-phantom training loop) — the basis protocol must
  admit them as v2 plug-ins.
- Noise sweeps (the knob exists; the experiment is deferred).
- GPU/torch port (the projector interface must make this a drop-in).
- Real sinogram data.

## Approach decision

The pivotal choice is how to forward-project a continuous field.

- **Chosen: custom quadrature projector over continuous fields.** Line
  integrals are computed directly through the analytic phantom and through
  each fitted basis representation via composite Gauss–Legendre quadrature
  along rays. No rasterization exists anywhere in the measurement path —
  essential because the experiment's variable *is* sub-voxel information
  preservation. Pure numpy/scipy; everything is already installed
  (Python 3.13, numpy 2.4, scipy 1.16, scikit-image 0.25).
- **Rejected as primary: supersampled grid + `skimage.transform.radon`.**
  Reintroduces discretization at the supersample pitch and adds the library
  projector's own interpolation artifacts — the instrument would confound
  the measurement. Retained as an independent cross-check in tests.
- **Rejected for v1: torch GPU projector.** Harder to validate first; CPU is
  fast enough in 2D. The later continuous-point-reconstruction stage will
  want differentiability, so the projector consumes a pure
  "evaluate field at points" callable to keep a torch port drop-in.

**Amendment (2026-07-03, planning):** For the RBF bases the sinogram is
computed exactly without quadrature: a fitted RBF field is a weighted sum
of radial kernels, and a radial kernel's line integral depends only on the
center-to-ray distance (closed form for the Gaussian; one-time tabulated
chord integral for Wendland). This is still continuous mathematics — no
rasterization — roughly 100× faster than quadrature, and doubles as an
independent oracle for the quadrature projector (both paths must agree on
the same fitted field; asserted in tests). Benchmark runs use a 250-angle
profile (geometry default remains 500); all run parameters are recorded in
the results header. FBP for the reconstruction-fidelity metric is implemented in-package (ramp filter + backprojection matched to our conventions) instead of `skimage.iradon`, whose image-axis conventions differ from ours; the forward cross-check against scikit-image remains.

## Conventions

- Field domain: the square `[-N/2, N/2]²` in voxel units, `N = 256`.
  Grid pitch is 1.0 voxel; grid nodes at half-integer centers.
- Radon convention: the projection at angle θ and detector coordinate r is
  the integral of f along the line `x·cosθ + y·sinθ = r`. Ray points are
  `p(s) = r·(cosθ, sinθ) + s·(−sinθ, cosθ)`.
- Angles: 500 evenly spaced over `[0, π)`. Detector: 363 bins
  (≈ √2·N) spanning `r ∈ [-181, 181]`.
- Quadrature: composite Gauss–Legendre along each ray over the grid
  diagonal, ≥ 2 points per voxel unit. Convergence is verified by doubling
  the order and requiring agreement (see Testing).

## Components

Package `sinogram_testbed/` at repo root; entry point `run_benchmark.py`;
tests under `tests/` (pytest).

### `phantoms.py`
- `Sheet`: a centerline (straight segment or circular arc) with a Gaussian
  cross-profile — contribution `A·exp(−dist²/(2σ²))` where `dist` is the
  Euclidean distance to the centerline (segment/arc distance handled
  analytically, including endpoints). Defaults: amplitude `A = 1.0`,
  FWHM = 1.5 voxels (σ ≈ 0.637).
- `Phantom`: a list of sheets; evaluates the total field and each sheet's
  field separately at arbitrary points (both are needed by the metrics).
- Factories: `parallel_sheets(d)`, `converging_sheets(half_angle)`,
  `crossing_sheets(angle)`, `arc_sheets(radius, d)`.
- Separation sweep default: `d ∈ {0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0}`
  voxels (center-to-center). The sweep applies to the constant-separation
  geometries (parallel, arcs), which produce the headline `d_min` numbers.
  Converging and crossing sheets have separation varying along their length
  by construction; for those, resolvability is reported against *local*
  separation (binned along the sheet) rather than a phantom-level `d`.

### `bases.py`
- Protocol: `fit(samples, grid) -> representation`;
  `representation.evaluate(points) -> values`. All v1 bases are linear
  operators on the samples, so per-sheet contributions superpose exactly —
  this is what makes the SIR metric well defined. A test asserts linearity
  for every basis.
- `Bilinear`: coefficients are the samples; evaluation via
  `map_coordinates(order=1)`.
- `BicubicBSpline`: coefficients via `scipy.ndimage.spline_filter`
  (order 3, mirror boundary); evaluation via
  `map_coordinates(order=3, prefilter=False)`.
- `GaussianRBF(width)`: centers at grid nodes, kernel truncated at
  4·width (sparse); collocation solve with `scipy.sparse` (CG, diagonal
  preconditioner, Tikhonov `λ = 1e-8`); warn and record if unconverged.
  Width swept over `{0.5, 0.75, 1.0, 1.5}` voxels.
- `WendlandRBF(radius)`: Wendland C2 kernel, support radius 2.5 voxels
  default; same sparse collocation solve.

### `projector.py`
- `forward_project(field, angles, detector, quad) -> sinogram` where
  `field` is any callable on point arrays (analytic phantom or fitted
  basis). Vectorized over all rays; ~10⁸ field evaluations per sinogram
  runs in seconds in numpy.
- Closed-form oracle: the line integral of an infinite straight Gaussian
  ridge crossed at angle φ is `A·σ·√(2π)/|sin φ|`. Valid as a test oracle
  away from sheet endpoints and for `|φ|` above a small threshold; the
  oracle module documents and enforces its validity region.
- Optional Poisson noise: given photon count `I0`, transform
  `I ~ Poisson(I0·exp(−p))`, `p_noisy = −ln(I/I0)`. Default: disabled.

### `metrics.py`
All thresholds below are named constants with these defaults.
- **Separable angles**: from geometry alone, the two centerlines' traces at
  angle θ are separated by `Δr(θ)`; an angle is *separable* when
  `Δr(θ) ≥ 1.0 × FWHM`. (For curved sheets `Δr` is computed per closest
  approach of the projected traces within the region of interest.)
- **Two-peak resolvability**: within a detector window around the predicted
  traces, the profile resolves if it contains two local maxima whose valley
  is ≤ 80% of the lower peak (20% dip, Rayleigh-style). The resolvability
  fraction is the share of separable angles that resolve. `d_min` is the
  smallest swept separation with fraction ≥ 0.8. Full fraction-vs-d curves
  are reported, not just the scalar.
- **Signal-to-interference ratio**: per sheet i, within the window around
  sheet i's trace, `SIR_i(θ)` = energy of sheet i's projected contribution
  over energy of sheet j's — computed exactly via basis linearity, for both
  the ground-truth field and each representation.
- **Sinogram fidelity**: relative L2 and L∞ error of the basis sinogram vs
  the ground-truth sinogram; plus high-frequency energy retention along the
  detector axis in the band around `1/d` (where inter-sheet information
  lives).
- **Reconstruction fidelity (secondary)**: `skimage.transform.iradon`
  (Ram-Lak) applied to the basis sinogram; RMSE and max error vs the
  analytic field on the grid.

### `experiments.py` + `run_benchmark.py`
- Sweep phantoms × bases × separations; collect per-cell metrics into a
  tidy CSV; render matplotlib figures (resolvability curves per basis,
  `d_min` bar chart, example sinogram/profile panels); write
  `results/report.md` summarizing the ranking.
- `results/` is gitignored (generated artifacts); a finished report is
  copied into `docs/` manually when worth keeping.
- Every run records parameters (grid size, angles, quadrature order,
  thresholds, basis widths) in the CSV/report header for reproducibility.

## Data flow

```
Phantom (analytic, per-sheet evaluable)
  ├─ GT path:    evaluate continuous field → quadrature → GT sinogram
  └─ basis path: sample at voxel pitch → fit basis → evaluate at
                 quadrature points → basis sinogram
GT + basis sinograms + geometry → metrics → tidy CSV → figures + report
```

## Error handling

- Quadrature convergence: benchmark runs re-integrate a sample of rays at
  double order; disagreement above tolerance fails loudly.
- RBF conditioning: CG convergence monitored; unconverged fits are flagged
  in results rather than silently reported.
- NaN guards on every sinogram and metric output (`np.isfinite` checks),
  per the FP-stability lessons in `ARCHITECTURE_NOTES.md`.

## Testing (TDD)

- **Oracle agreement**: quadrature projector vs closed-form Gaussian-ridge
  integral, relative error < 1e-4 within the oracle's validity region.
- **Cross-check**: quadrature projector vs `skimage.transform.radon` on an
  8× supersampled smooth phantom, relative L2 error < 2%.
- **Basis exactness**: bilinear reproduces bilinear fields exactly;
  bicubic B-spline reproduces cubic polynomials on the grid interior.
- **Linearity**: `fit(a·f + b·g) = a·fit(f) + b·fit(g)` for every basis.
- **Metric sanity**: widely separated sheets resolve at all separable
  angles; coincident sheets (d = 0) never resolve; SIR increases
  monotonically with separation.
- **Determinism**: fixed seeds where randomness exists (noise knob).

## Success criteria

1. Test suite passes on Python 3.13 with the already-installed stack
   (numpy/scipy/scikit-image/matplotlib + pytest).
2. Full benchmark sweep (4 geometries × 4 bases × 7 separations) completes
   on CPU in under an hour.
3. Output includes a `d_min` table ranking the four bases, resolvability
   curves, and SIR/fidelity plots — a principled answer to "which
   continuous representation should the sheet-separation work use?"

## Dependencies

Runtime: numpy, scipy, scikit-image, matplotlib. Dev: pytest.
`requirements.txt` will be updated to reflect v1 reality (ASTRA/torch
entries move to a commented "later phases" section).
