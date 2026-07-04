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
