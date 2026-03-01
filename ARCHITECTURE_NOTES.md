# Architecture Notes

Preliminary thinking on model architectures for sinogram-domain surface
detection. Nothing here is finalized — these are starting points for
experimentation.

## Architecture A: Sinogram-Space Segmentation + Back-Projection

```
Sinogram patches (angle × detector_pos × slice)
        │
        ▼
   2D/3D U-Net (sinogram space)
        │
        ▼
   Per-pixel surface probability (in sinogram coords)
        │
        ▼
   Differentiable back-projection
        │
        ▼
   3D surface mask (voxel space)
        │
        ▼
   Loss against ground truth
```

**Pros**: Forces the model to solve the problem entirely in sinogram
space. Back-projection is linear and differentiable, so gradients flow
cleanly.

**Cons**: Ground truth is in voxel space, so the loss signal must travel
through the back-projection layer. Ambiguity in the sinogram→voxel
mapping may make learning harder.

**Key implementation detail**: The back-projection must be differentiable.
TorchRadon provides this. ASTRA does not natively support autograd, but
a custom `torch.autograd.Function` wrapper is feasible.

## Architecture B: Learned Reconstruction + Segmentation

```
Sinogram patches
        │
        ▼
   Learned FBP (differentiable filtered back-projection)
        │  ← learnable filter kernel replaces Ram-Lak
        ▼
   Reconstructed volume (intermediate, learned)
        │
        ▼
   3D U-Net (voxel-space segmentation)
        │
        ▼
   Surface mask
```

**Pros**: End-to-end training lets the model learn a reconstruction
filter optimized for surface detection rather than visual fidelity.
The segmentation head operates in familiar voxel space.

**Cons**: Two-stage model with more parameters. The "learned
reconstruction" may converge to something close to standard FBP,
yielding little gain.

**Reference**: Adler & Oktem (2018), "Learned Primal-Dual
Reconstruction."

## Architecture C: Dual-Domain Fusion

```
Sinogram patches ──────────► Sinogram encoder ──► sinogram features
                                                         │
                                                    [Fusion]
                                                         │
Voxel patches ──────────────► Voxel encoder ────► voxel features
                                                         │
                                                         ▼
                                                   Decoder head
                                                         │
                                                         ▼
                                                   Surface mask
```

**Pros**: Uses both data representations. The model can learn to rely
on whichever domain provides better signal for each region. This is
the most flexible approach and most likely to outperform voxel-only.

**Cons**: Requires careful alignment between sinogram features and
voxel features. Need to map between Radon coordinates and Cartesian
coordinates at the feature level. Also requires access to both the
sinograms and the voxels at inference time.

## Architecture D: Direct Sinogram Classification

Simplest possible approach — a pure classification model.

```
Sinogram patch → CNN → binary label (surface / not surface)
```

Per-voxel: for each voxel (x, y, z), extract the sinusoidal trace
through the sinogram stack, classify it as surface/non-surface.

**Pros**: Trivially simple. Good for establishing a minimum viable
baseline.

**Cons**: No spatial context. Each voxel classified independently.
Likely poor performance but useful as a sanity check.

## Sinogram Geometry for Vesuvius Data

The Diamond Light Source scans use **parallel beam** geometry:
- Each projection is a 2D image (detector_x × detector_y)
- Projections are taken at evenly spaced angles over 180 degrees
- Parallel beam simplifies the forward/back-projection math
  (no cone-beam corrections needed)

A voxel at position (x, y, z) traces a **sinusoidal curve** through
the sinogram: at angle θ, the voxel projects to detector position
r = x·cos(θ) + y·sin(θ). The z coordinate maps directly to the
detector's vertical axis.

This sinusoidal structure is important for architecture design — the
model needs to learn or be told about this geometry.

## Lessons from vesuvius_challenge to Carry Forward

From the voxel-based pipeline work:

1. **FP16 stability**: Loss functions must be computed in FP32 even
   under AMP. Use `torch.amp.custom_fwd(cast_inputs=torch.float32)`.
2. **NaN guards**: Always check `torch.isfinite(loss)` before backward.
3. **Focal + Dice composite loss**: Worked well for the class-imbalanced
   surface detection task.
4. **Deep supervision**: Auxiliary losses at intermediate decoder levels
   improved convergence (V2 finding).
5. **Post-processing matters**: The 1st place post-processing pipeline
   (binary closing, height-map patching, hole plugging, fill holes)
   improved scores significantly. Same post-processing should apply to
   predictions from any architecture.
6. **Patch size is critical**: Larger patches capture more context but
   cost more memory. The 1st place solution used 128→256 patch
   progression.
