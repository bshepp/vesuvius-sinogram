# Data Access Request — Raw CT Projections

Template for requesting raw sinogram/projection data from scanning
facilities. Adapt as needed for the specific institution.

---

**To**: [EduceLab / Diamond Light Source contact]

**Subject**: Request for Raw Projection Data — Vesuvius Challenge Scrolls

Dear [Name],

I am writing to request access to the raw CT projection data (sinograms)
for the Herculaneum papyrus scroll segments used in the Vesuvius
Challenge surface detection competition.

## Research Purpose

I am investigating whether surface detection models can achieve higher
accuracy by operating directly on raw projection data rather than on
reconstructed voxel volumes. The hypothesis is that standard
reconstruction algorithms (e.g., filtered back-projection) make lossy
filtering choices that discard discriminative signal — particularly in
the low-contrast, tightly compressed regions of the papyrus scrolls
where adjacent layers have nearly identical X-ray absorption.

## Specific Data Requested

- Raw 2D projection images (sinograms) corresponding to the scroll
  segments released for the Vesuvius Challenge surface detection task
  (Fragments 1-3, and any available scroll segments)
- Acquisition metadata: projection angles, detector geometry, beam
  energy, exposure parameters
- Any dark-field / flat-field correction images used in preprocessing

## Intended Use

- Train and evaluate sinogram-domain deep learning models for surface
  detection
- Compare performance against voxel-domain baselines
- All work will be conducted in accordance with any data use agreements
  you require

## Data Handling

- Data will be stored on encrypted local storage
- Will not be redistributed without explicit permission
- Happy to sign any required data use agreement

## Outputs and Community Benefit

- Trained models and code will be made publicly available
- Results and methodology will be shared with the Vesuvius Challenge
  community
- Any publications will acknowledge data providers and cite relevant
  scanning papers

## Background

I have been working on the Vesuvius Challenge surface detection task
using voxel-based deep learning (3D U-Net variants with deep supervision
and multi-scale fusion). My best submission achieves a 0.449 Dice score
on the private leaderboard (0.433 public). This work is documented at:
https://github.com/bshepp/volumen

I am eager to explore whether the raw measurement data can push
detection accuracy further, especially on the challenging regions where
current voxel-based models struggle.

Thank you for considering this request. I am happy to discuss the
research in more detail or provide any additional information you may
need.

Best regards,
[Your name]
[Your affiliation / contact info]

---

## Contacts

### EduceLab (University of Kentucky)
- Website: https://educelab.engr.uky.edu
- Vesuvius Challenge data releases: https://scrollprize.org/data
- Key people: Prof. Brent Seales (Principal Investigator)

### Diamond Light Source (UK)
- Website: https://www.diamond.ac.uk
- Beamline I12 (JEEP) — likely beamline for high-energy tomography
- Contact through user office: https://www.diamond.ac.uk/Users/
