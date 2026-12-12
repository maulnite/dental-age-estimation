# Stage 04 photometric style screen — running

**Completed update:** the [verified final report](2026-12-12-style-screen.md)
records completion at **18:35:58 UTC, 2026-12-12**, selected epoch 14 after
19 epochs, source MAE 3.0714 and target MAE 4.6316. Primary target macro MAE
improves 6.3763 → 5.6879, conditional group interval for the difference
[−1.0880,−0.2414]. All 38 restored payloads/four finished cloud runs verify.
The record below preserves the launch witness and information available then.

**One new training job is running in the background; final scores are pending.**
This Notebook-04-inspired comparison asks whether training brightness,
contrast and gamma variation improves transfer from IIUM to FKG UB.
The recovered, independently verified source-only run **vvse0sii** is reused
as the matched control; it is not retrained or used as a warm start.

**[Frozen protocol](../style-screen-protocol.md) ·
[Specification](../../configs/style-screen.yaml) ·
[A100 proof](../../configs/style-screen-preflight.json) ·
[Live W&B 8hxdeato](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/8hxdeato)**

## Launch and controls

Launched **18:02:15 UTC, 2026-12-12 / 01:02:15 WIB, 2026-12-13**, from clean
Git **`7e54789`**. Detached controller/session PID **72345**, parent PID **1**;
worker PID **72371**. The process uses durable file logs and remains running
after the assistant turn. Check status instead of invoking launch again.

Only the training photometric package changes: brightness multiplier
[0.75,1.25], contrast [0.70,1.30], gamma exponent [0.75,1.30] with probability
0.60. A local hash-seeded per-image/epoch RNG shares parameters between
views and consumes no global RNG. Original affine/autocontrast operations,
their random draws, deterministic evaluation and label-free geometry remain
unchanged. This is one package contrast, not separate component ablations.

Both arms restart from the same original external pretrained DINOv3
ConvNeXt-Tiny weights, zero standardized head, backbone LR **3e-6** and head
LR **2e-4**. Source-only standardization, dual views 320×640, Huber loss,
batch 16, AMP, cosine schedule, source-MAE selection and patience stay fixed.
All training uses seed **20260903**. The new trainer's scientific functions
are AST-identical to the original; only its dataset factory changes.

IIUM folds 1–4 provide **1,074 training images**, with **270 IIUM fold-0**
source-validation images. Only after source-only checkpoint selection, score
the same previously evaluated **75 FKG UB fold-0** development images.
The historical holdout is excluded. Target images/statistics do not enter
training, normalization or checkpoint selection.

## Pre-execution evidence

All **311 tests** pass. The independent model verifier was also rehearsed
against all 20 saved control epochs and its 15 restored payloads.

The training-only tensor audit uses 12 hash-selected IIUM images, two per
age bin. Identity-style tensors are bitwise identical to baseline, style
preserves baseline affine/autocontrast RNG, and evaluation tensors/RNG are
identical. Actual style tensors change, remain finite and use epoch-specific
parameters. The diagnostic is independently seeded and restores the caller's
CPU RNG. Only aggregate evidence is uploaded.

[Preflight 0wkhnc18](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/0wkhnc18)
passes physical batches **2/16**, two successful updates and one recorded AMP
skip each, finite weights, both parameter groups changed, original backbone
fingerprint, correct source-mean zero-head output and bitwise serialized
replay. Batch-16 peak allocation is **8.08 GiB**. All four numeric payloads
were restored/rehashed and the finished cloud state checked before launch.
Preflight weights are discarded. Training uses four CPU threads, two workers,
one GPU process and a 20% CUDA allocator cap.

## First-epoch witness

The [machine-readable startup witness](style-screen-launch-health.json)
checks the live detached controller/worker, running cloud job and
**COMMITTED** first checkpoint whose remote digest matches the checked bytes.

| IIUM source-validation measure | Epoch 1 |
| :-- | --: |
| MAE | **5.3361 years** |
| Prediction SD | **9.5281 years** |
| R² | 0.6972 |
| Successful optimizer updates | 62 |
| AMP skipped attempts | 6 |
| Recorded epoch computation | 132.5 seconds |

Checkpoint model tensors are finite and saved AdamW step counters equal 62.
Initialization/source statistics match the recovered control, both initial
LRs remain correct and the scientific-config guard permits only the registered
photometric package. No target prediction file exists at this witness.
Predictions have substantial spread at startup; final stability, selected
source metrics and the primary target comparison remain pending.

## Monitoring and completion

```bash
.venv/bin/python scripts/style_screen.py status
```

Outputs: `runs/stage04-style-v1/`; controller log:
`artifacts/style-screen-controller.log`; training log:
`runs/stage04-style-v1/logs/training.log`. Launch receipt/start ticks protect
against duplicate jobs and stale PID identification.

Maximum **20 epochs**, source-MAE patience **5**. The matched control took
**37 min 47 s** end to end, so approximately **40–50 minutes** is a provisional
estimate including photometric processing and final verification; early
stopping and shared-resource conditions affect duration.

Each improved checkpoint is backed up to private W&B with model, optimizer,
scheduler, scaler and RNG states. After training the controller restores the
final model, compares with the saved control, restores the summary and runs
independent CPU reconstruction of epochs, selection, metrics and four paired
group-bootstrap intervals. Final proof: `runs/stage04-style-v1/verification.json`.
The expected final inventory is **38 payloads across four finished runs**,
including the reused control and new preflight; verification is still pending.

## Predeclared interpretation

The **single primary exploratory contrast is target macro MAE**, style minus
the control's **6.3763**. Target MAE (control 5.2965) and source MAE/macro MAE
are secondary. Report paired 1,000-draw whole-group bootstrap intervals;
these condition on selected checkpoints and omit training/selection/adaptive
history uncertainty. Source-health guards do not select checkpoints or
promote subsequent experiments.

This is a single-seed exploratory follow-up on previously evaluated
development cohorts. It is not a fresh external test or exact Kaggle recipe
replay. No radiographs are uploaded; patient-level artifacts remain excluded
from public Git. No additional seed, full CV, CORAL/DANN, normalization
method or subsequent training is launched automatically.
