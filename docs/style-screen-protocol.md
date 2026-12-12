# Stage 04 — source-only photometric style screen

Authorized after the [completed IIUM LR intervention](results/2026-12-12-iium-lr-repair.md).
Question: does training-time variation in radiographic appearance improve
transfer to the previously evaluated FKG UB development subset?

**One new scientific job**, seed **20260903**, maximum 20 epochs/patience 5.
The viable IIUM run **vvse0sii** is reused as control: source-validation MAE
3.1835, FKG target MAE 5.2965, target macro MAE 6.3763. Preserve its original
weights/configuration/predictions and cloud bundle.

## Intervention and matched controls

Only the **training photometric augmentation package** changes:

| Component | Registered intervention |
| :-- | :-- |
| Brightness multiplier | Uniform [0.75, 1.25] |
| Contrast multiplier | Uniform [0.70, 1.30] |
| Brightness/contrast order | Random, shared between both views |
| Gamma exponent | Uniform [0.75, 1.30], probability 0.60; otherwise 1 |
| Placement | After baseline affine/autocontrast, before tensor/ImageNet normalization |
| Parameter RNG | Local Python RNG seeded by SHA-256 of seed, epoch and sample ID |
| View coupling | The same parameters for global/local views |

These draws consume no global Python/NumPy/Torch RNG. The baseline affine
and autocontrast settings and draws remain intact, as does their cross-view
replay. Epoch/sample-specific style prevents a fixed per-image perturbation.
Style uses no age/source-label values, target images or target statistics.
The factor is this combined package; its components are not individually ablated.

Everything else stays matched to the control: original external pretrained
DINOv3 ConvNeXt-Tiny restart, zero standardized head, dual views 320×640,
label-free geometry, source-only mean/sample SD, Huber δ5 / source SD²,
AdamW backbone LR **3e-6** / head **2e-4**, decay 1e-4, clip 5, cosine floor
1e-6, uniform sampling, physical batch 16, AMP scale 65,536 and the existing
worker/epoch-derived seeds. No continuation from the selected control weights.

The new training module copies the existing initialization, optimization,
selection and export functions verbatim; tests compare their ASTs. Its only
factory change is the dataset. A scientific-config guard permits only the
registered image augmentation name/settings. Evaluation uses the original
deterministic transform, with bitwise tensor/RNG equality checked.

Specification: [`style-screen.yaml`](../configs/style-screen.yaml). It pins
the completed parent/control proof and restored bundle, historical reference,
environment through its parent, and scientific source hashes.

## Data and target-label access

Train on **1,074 IIUM source folds 1–4**, select on **270 IIUM fold-0 rows**,
then score the same **75 FKG UB fold-0 rows** after immutable checkpoint
selection. Near-duplicate groups remain disjoint. The historical 288-image
holdout is excluded. FKG folds 1–4 are unused in this source-only arm.

Checkpoint selection remains source-validation MAE, improvement >1e-4,
first tie retained, patience 5. No target loader or target score is used
during training/selection. Target scoring occurs regardless of outcome;
failed/collapsed outcomes remain recorded. No hyperparameter search or
automatic method promotion follows target results.

The model pipeline and earlier LR intervention have already been inspected
on development cohorts, including this target subset. This is an exploratory
follow-up with explicit controls, not a fresh external test or a fully
target-independent pipeline-selection claim.

## Predeclared comparisons

The **single primary exploratory contrast** is FKG target **macro MAE**,
style minus saved control. Target overall MAE and source-validation MAE/
macro MAE are secondary. Use 1,000 paired whole-group bootstrap draws, seed
20260903; macro draws retain all observed bins and require ≥950 valid draws.
Intervals are conditional on selected checkpoints and this adaptive research
history; no seed/training/selection uncertainty or multiplicity correction.

Report source and target MAE, RMSE, R², bias, prediction SD, within-1/2/5
years, age-bin errors, 45+ macro MAE and historical 30+ macro MAE. FKG fold 0
has no 60+ cases; retain the common-bin report. Preserve every source epoch's
metrics and predictions. Report source-health diagnostics using the existing
spread ≥1 year and gain ≥0.5 years versus the source-training median; these
do not change checkpoint selection or authorize further training.

## Validation and execution

Before GPU work, pass the full suite and exercise the independent model
verifier on all 20 epochs of the saved control. Unit tests cover local RNG,
shared view parameters, label independence, identity-style equivalence,
unchanged evaluation, copied scientific functions and forbidden changes.

A training-only CPU audit checks **12 hash-selected IIUM images**, two per
age bin: original vs identity-style tensor equality, unchanged baseline RNG,
evaluation equality, finite/changed styled tensors and epoch-specific draws.
No radiographs or input tensors are uploaded. Then run A100 preflight at
batches 2/16, two successful updates each, correct initial source-mean output,
original backbone fingerprint, finite parameters, both groups changed and
bitwise serialized replay. Discard technical weights. Upload/restore four
numeric preflight payloads and pin the proof before scientific launch.

Resources: four CPU threads, two workers, one GPU process, allocator cap .2,
≥12 GiB free GPU memory. The detached controller preserves durable logs and
process identities, refuses duplicate launches, backs up each improved
checkpoint, then automatically restores model/summary bundles and performs
independent CPU reconstruction of epochs, selection, metrics and comparisons.

```bash
.venv/bin/python scripts/style_screen.py preflight
# Pin the restored proof, commit/push, then launch once:
.venv/bin/python scripts/style_screen.py launch
.venv/bin/python scripts/style_screen.py status
```

Outputs: `runs/stage04-style-v1/`; final proof:
`runs/stage04-style-v1/verification.json`. W&B group `stage04-style-v1`, same
private workspace. Public Git contains code/config and aggregates only.
No radiographs uploaded, extra seed, full CV, target adaptation, CORAL/DANN,
intensity-normalization method or subsequent training suite is launched.

## Historical deviations

Notebook 04 used EfficientNet-B0, 256×512 inputs, a different inner split,
15 epochs/patience 4/batch 24 and a stronger full augmentation recipe. Its
style arm also changed affine strength and autocontrast probability. This
server arm isolates its brightness/contrast/gamma components while preserving
the verified dual-view low-LR control. PIL torchvision gamma arithmetic and
the independent per-image RNG are explicit implementation differences. This
reproduces the research question under harmonized controls; no exact Kaggle
numerical replay is claimed. Normalization, CORAL/DANN and mechanism ablations
remain later, separately specified experiments.
