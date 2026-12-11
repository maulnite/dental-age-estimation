# Stage 08C — single-seed fold-0 representation screening

Orie authorized this stage on **2026-12-11** after the completed 08B study.
Family `representation-screen-v1`; [specification](../configs/representation-screen.yaml).
Freeze code before technical audits; finalize and commit audit/preflight pins
before scientific training. Preserve all previous sources and run records.

## Four variants and comparisons

| Variant | Input geometry | Model |
| :-- | :-- | :-- |
| stretch_256 | Direct RGB resize, 256 H × 512 W | Existing standardized ConvNeXt-Tiny DINOv3 |
| letterbox_256 | Aspect-preserving resize and centered black padding, 256 × 512 | Same single-view model |
| letterbox_320 | Same letterbox rule, 320 × 640 | Same single-view model |
| dualview_320 | Letterbox panorama + local dental crop, each 320 × 640 | One shared backbone; concatenate global, local, absolute difference; LN → dropout .2 → zero linear |

Geometry, resolution and the local-view/fusion bundle are the intended changes.
The dual head has three times the input dimension; this is part of the declared
fusion intervention, not isolated proof of extra anatomical information.

Use only **training seed 20260903** and frozen development **fold 0**: 1,382
training / 345 validation images, from the existing 1,727-image manifest.
No re-splitting, holdout scoring, site-specific tuning or seed replicas.
This is validation-selected single-fold screening, not five-fold OOF and not
an independently unseen test. The 08A ensemble's 2.7188 pooled OOF score belongs
to a different evaluation population; use matched fold-0 controls here.

## Common low-LR recipe and control reuse

Reuse the stable low-LR DINOv3 control **9b44322d** only after verifying its
complete model bundle, restored checksums, labels/membership, exact augmented
input tensors and initial model/RNG equality. Its fold-0 MAE is 2.5871. Retain
its original config/provenance and link the existing artifact; do not refit.
Three new jobs run sequentially: letterbox_256 → letterbox_320 → dualview_320.

All variants retain pretrained weight bytes, train-only mean/std (ddof=1),
standardized target/head, Huber delta equivalent to five raw years, AdamW
backbone LR **3e-5**, head LR **2e-4**, WD 1e-4, common absolute cosine floor
1e-6, **20 epochs**, **patience 5**, MAE checkpoint selection with minimum
improvement 1e-4, **physical batch 16**, workers 2, AMP scale 65536, clip 5,
CPU threads 4, deterministic operations and GPU allocator cap **20%**.
There is no LDS or gradient accumulation. Stop if this common batch cannot
pass preflight; do not silently change a variant's batch.

Keep baseline augmentation: affine ±3°, translation .02, scale .97–1.03,
autocontrast .15, ImageNet normalization. Apply geometry before augmentation.
For dual views reuse identical Torch augmentation draws and restore the
post-global RNG state, so the global input and subsequent RNG stream match
the high-resolution single-view control. Local coordinates still refer to
the local crop. The training epoch computation remains AST-identical to the
frozen low-LR trainer; only dataset and model factories are changed.

## Label-free local crop and private audit

Follow historical geometry: grayscale >5 defines content; fewer than 100
nonblack pixels falls back to the full image. Within that content bounding
box take x **[.04,.96]**, y **[.18,.92]**, round coordinates and clamp to at
least 2×2 pixels. Letterbox with PIL bilinear resize, rounded dimensions,
centered black padding. Preserve the image's original orientation.

The crop is a broad geometric heuristic, not a validated dental segmentation.
Review private contact sheets of **eight training images per institution**,
selected by evenly spaced aspect-ratio ranks, without looking at validation
performance. Include original/stretch/letterbox/local views. Store images and
sample-level coordinates only under ignored `artifacts/`. Never upload them
to W&B or Git. A separate aggregate visual review must pass before launch.

Audit 120 real augmented stretch/control tensor pairs for bitwise equality,
and 12 global dual/single tensor/RNG pairs. Check original pretrained model
state and CPU RNG equality for the reused stretch path. Bounded GPU canaries
use training images only, start at batch 2, then 8, then **16** for every
variant; verify finite losses, real updates in both optimizer groups, memory
and checkpoint replay. These weights are technical checks, not candidates.
Back up the numeric preflight bundle and verify its cloud download.

## Frozen evaluation and interpretation

Primary comparison: **dualview_320 − letterbox_320 validation MAE**.
Secondary comparisons: letterbox_256 − stretch_256; letterbox_320 −
letterbox_256; letterbox_320 − stretch_256; dualview_320 − stretch_256.
Keep all variants, failed/constant-output evidence and unfavorable outcomes.
Report MAE, RMSE, R², bias, macro age-bin MAE, within-1/2/5 accuracy, explicit
45+ and historical 30+ macro MAE, source/age subgroups and equal MAE/macro
composite descriptively. Do not change checkpoint selection to composite.

Use **1,000 paired candidate near-duplicate-group bootstrap draws**, analysis
RNG 20260903, fitted predictions fixed. These conditional screening intervals
omit training, checkpoint/configuration selection, seed and multiplicity
uncertainty. No tail/composite CI or independent confirmation is claimed.
Five-fold confirmation, model promotion, further representation variants,
image-level specialists and multi-seed robustness require a later specification;
the queue never starts them automatically or applies the notebook's absolute
score gates as confirmatory tests.

Historical deviations are explicit: one seed and verified fold 0 rather than
two seeds on the old separate screening split; shared stable low-LR recipe
instead of stronger augmentation/LDS/head LR 3e-4; batch 16 everywhere instead
of differing microbatches/effective batch 16/18; synchronized dual augmentation.
Historical notebooks remain method references and are preserved byte for byte.

## Tracking and detached operation

W&B starts before each technical/scientific fitting job; configurations record
source/data/spec/weight hashes, clean Git revision, environment, seed, split,
epoch metrics and timings. Save best/last full-state checkpoints and back them
up from the first improvement. Restore and verify every completed model bundle
before proceeding to the next job; verify numeric summary after all variants.
No radiographs are uploaded. Existing model/OOF artifacts remain immutable.

```bash
.venv/bin/python scripts/audit_representation_geometry.py
.venv/bin/python scripts/preflight_representation.py
# Finalize/commit evidence, then detach the sequential controller.
.venv/bin/python scripts/run_representation_screen.py
.venv/bin/python scripts/status_representation_screen.py
```

The assistant launches the controller in an independent Linux session with
durable logs, confirms one healthy epoch/checkpoint and leaves it running.
Scientific outputs: `runs/representation-screen-v1/`; private geometry audit:
`artifacts/representation-geometry-audit-v1/`. Monitor only project processes;
never alter other users' GPU processes or replace shared packages.

## Completed technical evidence

Before scientific launch, **163 tests** passed. The geometry audit verified
120 bitwise-equal augmented stretch/control pairs and 12 equal global-view/RNG
pairs. Sixteen training examples from both institutions were reviewed privately.
See the pinned [geometry audit](../configs/representation-geometry-audit.json)
and [aggregate visual review](../configs/representation-visual-review.json).

The [GPU preflight](../configs/representation-preflight.json), clean Git
`da5fa15`, passed for all four variants at batches 2, 8 and 16: four real
updates per variant, both parameter groups changed, finite parameters and
bitwise checkpoint replay. Batch-16 peak allocated memory was **2.83 GiB**
for stretch/letterbox-256, **4.22 GiB** for letterbox-320 and **7.98 GiB** for
dualview-320. Stretch initial model state and CPU RNG matched the original
control. [W&B hvhmqxd4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/hvhmqxd4)
finished; both numeric payloads were downloaded and checksum-verified. No
validation ranking or scientific model selection occurred in these checks.
