# Sinogram testbed benchmark report

> **Correction, 2027-01-01: the bilinear and bicubic results below are wrong.** The two
> grid bases were mirrored beyond the edge of the grid, and the benchmark's rays reach past
> that edge, so their projections included ghost copies of the sheets. The code is fixed.
> The RBF and ground-truth rows are not affected.
>
> `rel_l2` at d = 1.0, full-scale parameters. The RBF column is from the original run.
>
> | geometry | bilinear, was | bilinear, fixed | bicubic, was | bicubic, fixed | best RBF |
> |---|---|---|---|---|---|
> | parallel | 0.468 | 0.038 | 0.471 | 0.003 | 0.006 |
> | arcs | 0.963 | 0.034 | 0.973 | 0.005 | 0.005 |
> | converging | 0.203 | 0.055 | 0.197 | 0.018 | 0.013 |
> | crossing | 0.200 | 0.045 | 0.196 | 0.008 | 0.009 |
>
> So the statement below that the grid bases are 1–2 orders of magnitude worse than the
> RBFs does not hold. Bicubic is about as accurate as the best RBF, and bilinear is close to
> the narrowest one (w=0.5). `hf_retention` for the grid bases also changes. Bilinear still
> does not resolve the two sheets on arcs at d = 3.0 (fraction 0.19).
>
> Only some cells were rerun, without the FBP metric: d = 1.0 on all geometries, d = 2.0 on
> parallel, and d = 3.0 on parallel, arcs and converging. The `d_min` result did not change
> in any of them. The rest of this report is the original text and still needs a full rerun.

Full-scale run of the Phase-1 synthetic touching-sheet benchmark
(`python run_benchmark.py --out results/full`), completed 2026-07-04.
Wall time approximately 31.5 minutes (28 cells, launched 23:54, results
written 00:26 — within the 1-hour budget; no parameter deviations).

## Run notes

- **Convergence flag:** `fit_converged` is `False` for the
  `gauss_rbf_w1.5` basis (Gaussian RBF, width 1.5 voxels) on **all 28
  cells** — every geometry (`parallel`, `arcs`, `converging`,
  `crossing`) at every separation (0.25, 0.5, 0.75, 1.0, 1.5, 2.0,
  3.0). All other bases converged on every cell. The w=1.5 rows are
  retained in the results but should be read with that caveat; the
  basis shows the worst `rel_l2` of any representation on three of
  four geometries (parallel, converging, crossing), consistent with a
  failed fit rather than a physical result; on the arcs geometry, the
  grid bases (bilinear, bicubic) are worse.
- **Converging geometry:** `d_min` is NaN for **all** representations
  *including ground truth*. The maximum resolvability fraction there is
  0.25 for every basis, below the 0.8 threshold — the short local sheet
  segments near the tangency point are separable at only a minority of
  angles. This is a property of the phantom/metric combination, not a
  basis defect.
- **Ground-truth resolution floor:** GT `d_min` = 2.0 voxels on
  parallel sheets, at the profile-overlap limit expected for FWHM-1.5
  Gaussian profiles (~1.5–2 voxels). At sub-voxel separations, the
  resolvability fraction and SIR are NaN for d ≤ 1.5 on the
  constant-separation geometries (no separable angles); HF-retention
  is NaN only for d ≤ 0.5
  (frequency band above detector Nyquist) and is finite at d = 0.75
  for every basis. At those sub-voxel separations only the
  reconstruction-fidelity metric (`rel_l2`) discriminates between
  bases, which is by design.
- **Fidelity ranking at sub-voxel separations** (mean `rel_l2` over
  d ≤ 1.0, lower is better): Gaussian RBF w=1.0 best
  (0.009–0.027 across geometries), then w=0.75, Wendland r=2.5, and
  w=0.5; grid bases (bilinear, bicubic) are 1–2 orders of magnitude
  worse than the converged RBFs on every geometry (rel_l2 0.20–0.47
  on parallel/converging/crossing; 0.96–0.97 on arcs);
  gauss_rbf_w1.5 is worst on three of four geometries (failed
  convergence) — on arcs even unconverged w1.5 sits below the grid
  bases.
  `rel_l2` is exactly 0 on all ground-truth rows, as required.
- **Bilinear on arcs:** bilinear is the only basis whose two-peak
  `d_min` is NaN on the arcs geometry (never reaches the 0.8
  resolvability fraction even at d=3.0, where ground truth and every
  other basis resolve) — the clearest discriminability loss observed.

## Parameters

- `grid_n`: `256`
- `pitch`: `1.0`
- `n_angles`: `250`
- `n_bins`: `363`
- `r_max`: `181.0`
- `separations`: `(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)`
- `gauss_widths`: `(0.5, 0.75, 1.0, 1.5)`
- `wendland_radius`: `2.5`
- `pts_per_panel`: `3`
- `fwhm`: `1.5`
- `noise_i0`: `None`
- `seed`: `0`
- `geometries`: `('parallel', 'arcs', 'converging', 'crossing')`
- `fbp_metric`: `True`

## d_min (smallest separation with resolvability fraction >= 0.8)

| geometry | basis | d_min (voxels) |
|---|---|---|
| arcs | bicubic | 3.0 |
| arcs | bilinear | nan |
| arcs | gauss_rbf_w0.5 | 3.0 |
| arcs | gauss_rbf_w0.75 | 3.0 |
| arcs | gauss_rbf_w1 | 3.0 |
| arcs | gauss_rbf_w1.5 | 3.0 |
| arcs | ground_truth | 3.0 |
| arcs | wendland_r2.5 | 3.0 |
| converging | bicubic | nan |
| converging | bilinear | nan |
| converging | gauss_rbf_w0.5 | nan |
| converging | gauss_rbf_w0.75 | nan |
| converging | gauss_rbf_w1 | nan |
| converging | gauss_rbf_w1.5 | nan |
| converging | ground_truth | nan |
| converging | wendland_r2.5 | nan |
| crossing | bicubic | 3.0 |
| crossing | bilinear | 3.0 |
| crossing | gauss_rbf_w0.5 | 3.0 |
| crossing | gauss_rbf_w0.75 | 3.0 |
| crossing | gauss_rbf_w1 | 3.0 |
| crossing | gauss_rbf_w1.5 | 3.0 |
| crossing | ground_truth | 3.0 |
| crossing | wendland_r2.5 | 3.0 |
| parallel | bicubic | 3.0 |
| parallel | bilinear | 3.0 |
| parallel | gauss_rbf_w0.5 | 3.0 |
| parallel | gauss_rbf_w0.75 | 3.0 |
| parallel | gauss_rbf_w1 | 3.0 |
| parallel | gauss_rbf_w1.5 | 3.0 |
| parallel | ground_truth | 2.0 |
| parallel | wendland_r2.5 | 3.0 |

Two important caveats on this table:

1. Ground truth's parallel d_min = 2.0 rests on a single separable angle (n_separable = 1 in the CSV), so the ground-truth-vs-bases distinction at d = 2.0 hinges on one angle resolving.

2. The converged bases "tie" at d_min = 3.0 only because no separation is swept between 2.0 and 3.0 — each basis's true d_min lies somewhere in (2.0, 3.0].

## Figures

The generated figures (d_min bar chart, per-geometry resolvability and
SIR curves, example profile) live alongside the raw CSV in
`results/full/`, which is gitignored; re-run
`python run_benchmark.py --out results/full` to regenerate them.
Files: `fig_dmin_bar.png`, `fig_example_profile.png`,
`fig_resolvability_{parallel,arcs,converging,crossing}.png`,
`fig_sir_{parallel,arcs,converging,crossing}.png`.
