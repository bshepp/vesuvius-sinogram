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
