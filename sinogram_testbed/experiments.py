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
    # Finite-sheet endpoint kinks (C1 breaks in the distance field) limit
    # composite GL to algebraic convergence on grazing rays (~3e-4 observed
    # for arcs); genuine under-resolution shows at 1e-2+. Gate at 5e-4:
    # above the kink floor, well below the 1e-3 metric tolerances.
    check_quadrature_convergence(
        phantom.evaluate, geo, angle_indices=[0, geo.n_angles // 2],
        tol=5e-4, pts_per_panel=cfg.pts_per_panel,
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
