# Research Plan: Sinogram-Domain Surface Detection

## Thesis

Discriminative signal for papyrus surface detection exists in raw CT
projections that is lost during standard filtered back-projection
reconstruction. A model trained on sinogram data can outperform
voxel-based models on low-contrast, tightly compressed scroll regions.

## Experiments

### Experiment 1: Forward Projection Baseline

**Goal**: Establish that surface detection from synthetic sinograms is
feasible and produces results comparable to voxel-based detection.

**Steps**:
1. Take a training volume from the Vesuvius dataset with ground truth labels
2. Generate synthetic sinograms via forward projection (parallel beam,
   500 angles, 0-180 degrees)
3. Train a 2D U-Net on sinogram patches to predict surface membership
4. Back-project predictions to 3D and evaluate against ground truth
5. Compare Dice score to the voxel-based V2 model (0.390 public /
   0.409 private LB as submission V5; best volumen submission: 0.433
   public / 0.449 private)

**Expected outcome**: Comparable or slightly worse performance, since
synthetic sinograms contain no more information than the voxels they
were projected from.

### Experiment 2: Noise Sensitivity Analysis

**Goal**: Determine whether the sinogram-domain model is more robust to
reconstruction artifacts.

**Steps**:
1. Generate sinograms with varying levels of Poisson noise
2. Reconstruct voxel volumes from the same noisy sinograms
3. Run both sinogram-domain and voxel-domain models on matched data
4. Compare degradation curves as noise increases

**Expected outcome**: Sinogram-domain model degrades more gracefully
because it doesn't compound noise through reconstruction.

### Experiment 3: Real Sinogram Transfer (requires data access)

**Goal**: Test the hypothesis that real sinograms contain useful signal
lost during reconstruction.

**Steps**:
1. Obtain raw projection data for at least one scroll segment
2. Fine-tune the sinogram-domain model on real projections
3. Compare to voxel model trained on reconstructed volumes from the
   same raw data
4. Analyze which scroll regions show the largest improvement

**Expected outcome**: Improvement on regions where papyrus layers are
tightly compressed (spacing < 10 voxels) or where contrast is lowest.

## Milestones

| # | Milestone | Dependency | Est. effort |
|---|-----------|-----------|-------------|
| 1 | Forward projection pipeline (ASTRA or TorchRadon) | None | 1-2 weeks |
| 2 | Sinogram data loader + patch extraction | M1 | 1 week |
| 3 | 2D U-Net training on synthetic sinograms | M2 | 1-2 weeks |
| 4 | Back-projection of predictions + evaluation | M3 | 1 week |
| 5 | Noise sensitivity experiments | M4 | 1 week |
| 6 | Data access request to EduceLab | None | Anytime |
| 7 | Real sinogram fine-tuning | M5 + M6 | 2-3 weeks |
| 8 | Paper draft | M7 | 2-3 weeks |

## Open Questions

- **Geometry encoding**: How should the model represent projection angle?
  Positional encoding? Separate angle channel? Angle-conditioned
  convolutions?
- **Resolution mismatch**: Real detectors have different pixel counts
  than the reconstructed voxel grid. How to handle the resolution mapping?
- **Partial angle reconstruction**: Can the model work with fewer
  projection angles than standard reconstruction requires? This would
  enable faster scanning with less radiation exposure.
- **Multi-scale in sinogram space**: The V3 multi-scale architecture
  from volumen worked at multiple patch sizes in voxel space.
  What's the analog in sinogram space?

## Potential Impact

If sinogram-domain detection outperforms voxel-domain detection on
real scroll data, this has implications beyond the Vesuvius Challenge:

- **Medical CT**: Direct sinogram segmentation could improve organ/tumor
  detection in low-dose CT where reconstruction noise is high
- **Industrial CT**: Non-destructive testing with fewer projections
  (faster scan time, lower cost)
- **Archaeology**: Better surface detection in fragile, low-contrast
  specimens where aggressive reconstruction filtering destroys detail

## Compute Requirements

Phase 1 (synthetic sinograms) can be done on a single GPU.
Forward projection of a 320^3 volume at 500 angles produces ~500 images
of size ~320x320 — roughly 100MB per volume. Training data fits
comfortably in memory.

Phase 2 (real sinograms) depends on the raw data size, which could be
significantly larger than the reconstructed volumes.
