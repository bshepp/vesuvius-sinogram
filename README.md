# Vesuvius Sinogram — Raw Projection Surface Detection

Direct surface detection from CT sinogram (raw projection) data, bypassing
the traditional reconstruction-then-segment pipeline.

## Motivation

Standard micro-CT pipelines reconstruct a 3D voxel volume from raw 2D
projections, then run segmentation on the voxels. The reconstruction step
makes lossy choices (filter kernel, grid spacing, interpolation) that may
discard discriminative signal — especially in low-contrast data like the
Herculaneum papyrus scrolls, where adjacent layers have nearly identical
X-ray absorption.

By learning directly from sinogram data, the model can decide what signal
to preserve rather than inheriting those decisions from a reconstruction
algorithm.

## Approach

### Phase 1: Forward Projection Training Pipeline

Before raw sinogram data is available, build the training infrastructure
using synthetic forward projections from existing voxel volumes.

1. **Forward project** reconstructed Vesuvius voxel volumes to simulate
   sinograms (Radon transform at multiple angles)
2. **Train a model** that maps sinogram patches → surface labels
3. **Validate** by comparing predictions against the known ground truth
   surface masks

This establishes the model architecture, data pipeline, and evaluation
framework so that when real raw projection data becomes available, the
transition is straightforward.

### Phase 2: Real Sinogram Data

Acquire raw projection data from EduceLab (University of Kentucky) or
Diamond Light Source and retrain/fine-tune the model on real measurements.
The expectation is that real sinograms contain signal lost during
reconstruction that could improve detection of tightly compressed or
low-contrast papyrus layers.

## Key Differences from Voxel-Based Detection

| Aspect | Voxel pipeline | Sinogram pipeline |
|--------|---------------|-------------------|
| Input | 3D density grid | Stack of 2D projections at varying angles |
| Spatial locality | Adjacent voxels = nearby in space | A surface point traces a sinusoidal curve across projections |
| Information | Post-reconstruction (filtered) | Pre-reconstruction (raw measurement) |
| Geometry | Cartesian | Radon / polar |
| Model must learn | Spatial features | Tomographic geometry + spatial features |

## Technical Components

### Forward Projection (Phase 1)

- **ASTRA Toolbox** or **TorchRadon** for GPU-accelerated forward projection
- Generate parallel-beam projections to match synchrotron geometry
  (Diamond Light Source uses parallel beam)
- Simulate ~500-1000 projection angles over 180 degrees
- Add realistic noise models (Poisson photon noise, detector readout noise)

### Model Architecture (exploratory)

Several architectures worth investigating:

- **Sinogram-space U-Net**: Operate directly in sinogram coordinates
  (angle × detector position), segment surfaces in projection space,
  then back-project the predictions
- **Learned reconstruction + segmentation**: End-to-end differentiable
  reconstruction (e.g., learned filtered back-projection) followed by
  3D segmentation — lets gradients flow back through reconstruction
- **Dual-domain**: Process both sinogram and reconstructed volume,
  fuse features from both domains

### Data Requirements

- Reconstructed voxel volumes from the Vesuvius Challenge (already available)
- Ground truth surface labels from the competition dataset
- Raw projection data (Phase 2, requires data access request)

## Data Access

The raw sinogram data is held by:

- **EduceLab**, University of Kentucky
  - Website: https://educelab.engr.uky.edu
  - Primary scanning group for the Vesuvius Challenge
  - Has been open about data sharing (released scroll volumes publicly)
- **Diamond Light Source**, UK
  - Synchrotron facility that performed some of the highest-resolution scans
  - Parallel beam geometry (simpler reconstruction, uniform resolution)

A formal data access request should include:
- Research purpose (novel sinogram-domain surface detection)
- IRB/ethics status (likely exempt for historical artifact data)
- Publication plans and data handling commitments
- Offer to share trained models and results back to the community

## Relationship to volumen

This project builds on the surface detection work in
[../volumen](../volumen/) (GitHub: [bshepp/volumen](https://github.com/bshepp/volumen)):

- Ground truth labels come from the same competition dataset
- The voxel volumes used for forward projection are the same training data
- Model evaluation uses the same metrics (Dice, surface Dice)
- Findings from the voxel pipeline (e.g., periodicity features, NaN
  stability guards) inform architecture decisions here

## Status

**Phase 1 (synthetic testbed) implemented.** The current research
direction is captured in
[vesuvius_pipeline_v3.md](vesuvius_pipeline_v3.md), which supersedes the
whole-volume segmentation framing above where the two differ: targeted
touching-sheet separation via continuous-basis reconstruction in
identified problem regions, combined with point-cloud residual analysis
(RESIDUALS) and perturbation-based manifold connectivity testing.
Phase-1 synthetic testbed implemented in `sinogram_testbed/` — run
`python run_benchmark.py`; latest results in `docs/`.

## Setup, tests and benchmark

Python 3.10 or newer. Everything runs on the CPU and needs no scan data.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                 # about a minute
python run_benchmark.py --fast   # reduced scale, written to results/benchmark
python run_benchmark.py --out results/full   # full scale, about half an hour
```

`results/` is not tracked by git.

## References

- Natterer, F. (2001). *The Mathematics of Computerized Tomography*. SIAM.
- van Aarle, W. et al. (2016). "The ASTRA Toolbox: A platform for advanced
  algorithm development in electron tomography." *Ultramicroscopy*, 157.
- Adler, J. & Oktem, O. (2018). "Learned Primal-Dual Reconstruction."
  *IEEE Transactions on Medical Imaging*, 37(6).
- Vesuvius Challenge: https://scrollprize.org
- EduceLab: https://educelab.engr.uky.edu

## License

Apache License 2.0. See [LICENSE](LICENSE). Copyright 2026 Brian Sheppard.
