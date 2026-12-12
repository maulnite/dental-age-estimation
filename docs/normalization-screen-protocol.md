# Stage 04 — source-only intensity normalization

Authorized after the [completed style screen](results/2026-12-12-style-screen.md).
Question: does the Notebook 04 percentile/CLAHE preprocessing package improve
IIUM → FKG transfer under the matched viable raw model's recipe?

**One new training job**, seed **20260903**, maximum 20 epochs/patience 5.
Reuse raw run **vvse0sii** as the primary control and style run **8hxdeato** as
a secondary reference. No model is retrained for reuse or used as a warm start.
Specification: [`normalization-screen.yaml`](../configs/normalization-screen.yaml).

## Registered change

The only changed scientific factor is the **per-image intensity preprocessing
package**, applied to training, source validation and target inference:

1. Read the original image as RGB, consistent with baseline decoding.
2. Compute the frozen label-free dental crop coordinates from this **raw**
   image, before any intensity change.
3. Convert the whole original to Pillow grayscale L. Compute the 1st/99th
   percentiles using NumPy linear interpolation.
4. Clip float32 `(gray − lo)/(hi − lo)` to [0,1], multiply by 255 and truncate
   to uint8. If `hi <= lo`, retain the original grayscale before CLAHE.
5. Apply OpenCV CLAHE: clip limit **2.0**, tile grid **8×8**. Replicate grayscale
   to RGB. This operates once on the whole original, before resize or padding.
6. Form global/local letterboxes at **320×640**, using the **raw** crop
   coordinates. Keep baseline affine/autocontrast, synchronized view RNG and
   final ImageNet tensor normalization unchanged.

There are no learned or pooled population statistics. Each evaluation image
supplies its own percentiles at inference; no target images enter training,
and no target labels enter normalization or checkpoint selection. Normalized
evaluation pixels intentionally differ from raw pixels. Coordinates,
padding policy, tensor sizes and baseline stochastic operations stay fixed.
The intervention combines grayscale conversion, percentile scaling and CLAHE;
these components are not individually ablated. No additional style package.

The dataset adapter copies the frozen original item-loading/RNG logic, changing
only the view-preparation call. Tests verify its AST after that substitution.
The new trainer's initialization, optimization, evaluation, selection and
export functions are AST-identical to the original source-only trainer; only
the dataset factory and additive environment recorder change.

## Matched controls and populations

Both arms restart from the original pinned external pretrained DINOv3
ConvNeXt-Tiny weights, zero standardized head, dual views, source-only
mean/sample SD, Huber δ5/source SD², uniform sampling, AdamW backbone LR
**3e-6** / head **2e-4**, decay 1e-4, clip 5, cosine floor 1e-6, batch 16,
FP16 AMP scale 65,536 and the existing worker/epoch-derived RNG seeds.

Train on **1,074 IIUM folds 1–4**, select on **270 IIUM fold-0** rows. Only
after immutable source-only selection, score the same **75 FKG UB fold-0**
development rows. All near-duplicate group boundaries remain disjoint.
FKG folds 1–4 are unused; the historical 288-image holdout remains excluded.
This target has already informed earlier exploratory pipeline development.

Select by source-validation MAE, improvement >1e-4, first tie retained,
patience 5, maximum 20 epochs. Target loaders/scores are created after
selection, regardless of outcome. Preserve unfavorable or collapsed results.

| Saved reference | Source MAE | Target MAE | Target macro MAE |
| :-- | --: | --: | --: |
| Raw, vvse0sii | 3.1835 | 5.2965 | 6.3763 |
| Style, 8hxdeato | 3.0714 | 4.6316 | 5.6879 |

Normalization vs style is a secondary comparison between two packages;
it cannot identify their interaction or the effect of combining them.

## Predeclared analysis

The **single primary exploratory contrast** is target **macro MAE**, normalized
minus raw. The remaining seven contrasts are secondary: target overall MAE,
source MAE/macro MAE against raw, plus all four against the saved style model.
Do not substitute a secondary contrast as primary after seeing scores.

Use 1,000 paired whole-group bootstrap draws, seed 20260903. Macro draws
retain every observed bin and require ≥950 valid draws. Intervals condition
on selected checkpoints and exclude training/seed/selection/adaptive-history
uncertainty; secondary intervals are unadjusted. Report RMSE, R², bias,
prediction SD, within-1/2/5 years, age-bin MAE, 45+ and historical 30+ macro
MAE, including common-bin support (FKG fold 0 has no 60+ cases).

Source-health diagnostics retain prediction SD ≥1 year and MAE gain ≥0.5
years against the source-training median. They do not select checkpoints,
trigger extra training or establish a feature-level mechanism.

## Dependency and numerical validation

OpenCV was absent from the project environment. Add only
**opencv-python-headless 4.8.1.78** (runtime 4.8.1), with existing NumPy
**1.24.1** unchanged. [Dependency pin](../requirements/normalization.txt).
No shared dependency is replaced. Use one OpenCV thread and disable OpenCL.
Pin runtime versions/build-information digest in the spec, record them in
config/preflight and add them to model environment provenance. Existing base
package records and completed runs are preserved.

Before launch, run the full suite. Specific tests cover independent reference
AST parity with the historical normalization function; exact output pixels
on black, constant, gradient, color and degenerate-percentile images; no
global RNG consumption; identity-preprocessing baseline tensor/RNG equality;
raw crop preservation; label independence; frozen trainer/item logic; and
rejection of undeclared optimizer, geometry, style and seed changes.

A CPU audit checks **12 hash-selected IIUM training images**, two per bin:
exact historical pixel parity, manual global/local reference views using raw
crop coordinates, unchanged baseline training RNG, finite changed tensors,
deterministic normalized evaluation and restoration of the caller's RNG.
Only numeric aggregates are published; no image/tensor uploads.

A100 preflight starts with physical batch **2**, then **16**: two successful
updates per batch, finite weights, both optimizer groups changed, correct
source-mean output, original pretrained fingerprint and bitwise serialized
replay. Discard technical weights. Restore/re-hash four numeric payloads and
pin the proof before scientific launch.

## Background execution and scope

Run from the project root with `.venv`; four CPU threads, two workers, one
GPU process, allocator cap .2 and ≥12 GiB free GPU memory. Clean committed
sources are required. The detached controller refuses duplicate launches,
keeps file-backed logs, backs up improved checkpoints, restores final model
and summary bundles, then independently reconstructs every epoch, selection,
metrics and all eight paired intervals. Expected direct inventory: **53
payloads / five finished runs**, including both reused reference models.

```bash
.venv/bin/python scripts/normalization_screen.py preflight
# Pin restored preflight, commit/push; launch once:
.venv/bin/python scripts/normalization_screen.py launch
.venv/bin/python scripts/normalization_screen.py status
```

Outputs: `runs/stage04-normalization-v1/`; controller log:
`artifacts/normalization-screen-controller.log`; final proof:
`runs/stage04-normalization-v1/verification.json`. W&B group
`stage04-normalization-v1`, same private workspace; public Git keeps code,
config and aggregate reports only.

Notebook 04 used EfficientNet-B0, a different split, single 256×512 input
and a different optimization budget. Its preprocessing arithmetic is
preserved, under the explicitly different harmonized dual-view recipe and
raw-coordinate crop policy. No exact Kaggle numerical replay is claimed.
No style+normalization combination, CORAL/DANN, target adaptation, full CV,
additional seed or later training suite is launched automatically.
