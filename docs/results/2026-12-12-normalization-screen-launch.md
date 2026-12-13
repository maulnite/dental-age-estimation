# Stage 04 intensity normalization — running

**Completed update:** the [verified final report](2026-12-12-normalization-screen.md)
records completion at **19:40:08 UTC, 2026-12-12**, selected epoch 10 after
15 epochs. Target MAE is 4.0152 and primary target macro MAE 5.1722 versus
raw 6.3763, conditional difference interval [−1.8007,−0.5961]. Source MAE
worsens to 3.5013. All 53 restored payloads/five finished runs verify;
publication rechecked 2026-12-13. The record below preserves the launch
witness and the information available at that time.

**One new scientific training job is running in the background. Final scores
are pending.** This Notebook-04-inspired arm tests per-image percentile
scaling + CLAHE against the verified viable raw control, keeping its training
recipe fixed. Completed raw/style models are reused unchanged.

**[Frozen protocol](../normalization-screen-protocol.md) ·
[Specification](../../configs/normalization-screen.yaml) ·
[A100 proof](../../configs/normalization-screen-preflight.json) ·
[Live W&B e4sudiaz](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e4sudiaz)**

## Launch and matched controls

Launched **19:03:52 UTC, 2026-12-12 / 02:03:52 WIB, 2026-12-13**, from clean
Git **`1d30412`**. Detached controller/session PID **77726**, parent PID **1**;
worker **77749**. File-backed logs survive the assistant turn. Inspect status
instead of invoking launch again.

The single changed factor is per-image intensity preprocessing. Convert to
grayscale, scale the original image's 1st–99th percentiles to uint8, then
CLAHE with clip 2.0/grid 8×8 and replicate to RGB. Apply once before global/
local views in training, validation and target inference. Crop coordinates
are computed from the raw image. Keep original affine/autocontrast draws,
view synchronization, padding and ImageNet tensor normalization intact.
Each inference image supplies its own percentiles; no population statistics
are fitted. This is a package contrast, not individual component ablations.

Both arms restart from the same pinned external pretrained DINOv3 ConvNeXt-Tiny,
zero standardized head, backbone LR **3e-6**, head **2e-4**, seed **20260903**,
dual views 320×640 and source-only age statistics. The original initialization,
optimization, selection and export functions remain AST-identical. Only the
dataset factory and additive dependency provenance recorder differ.

Train on **1,074 IIUM folds 1–4** images; select by source MAE on **270 IIUM
fold-0** images. Only after selection, score the same previously evaluated
**75 FKG UB fold-0** development images. No FKG training, target adaptation,
target-label checkpoint selection or historical holdout evaluation.

## Pre-execution evidence

All **336 tests pass**, including **25 normalization-specific tests**. They
check independent reference-function AST parity with Notebook 04, exact pixels
on synthetic edge cases, unchanged RNG, identity-preprocessing baseline tensor
equality, raw crop preservation, label independence, copied scientific logic,
rejection of hidden changes and the single-primary/eight-contrast assignment.

[Preflight yva10sf2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/yva10sf2)
audits 12 hash-selected IIUM training images, two per age bin. Exact historical
pixel arithmetic, manual raw-coordinate views, unchanged baseline augmentation
RNG, finite changed tensors and normalized evaluation replay all pass.

Physical A100 batches **2/16** each pass two successful optimizer updates and
one recorded AMP skip, finite parameters, both groups changed, original
pretrained fingerprint, source-mean zero-head output and bitwise serialized
replay. Batch-16 peak allocation is **8.08 GiB**. All four numeric preflight
payloads were cloud-restored/rehashed, finished cloud state checked and proof
pinned before launch. Technical weights are discarded; no radiographs uploaded.

OpenCV was absent; add only project-local **opencv-python-headless 4.8.1.78**
(runtime 4.8.1). NumPy **1.24.1** and existing shared packages stay unchanged.
Runtime/build digest is pinned and recorded in config/environment provenance.
One OpenCV thread, OpenCL disabled; four CPU threads, two workers, one GPU
process, allocator cap .2 and ≥12 GiB free memory at launch.

## First-epoch witness

The [machine-readable startup witness](normalization-screen-launch-health.json)
checks the detached controller/worker identities, running W&B job and
**COMMITTED** first checkpoint whose remote digest matches the checked bytes.

| IIUM source-validation measure | Epoch 1 |
| :-- | --: |
| MAE | **5.5681 years** |
| Prediction SD | **9.5979 years** |
| R² | 0.6435 |
| Successful optimizer updates | 62 |
| AMP skipped attempts | 6 |
| Recorded epoch computation | 132.8 seconds |

Checkpoint tensors are finite and saved AdamW step counters equal 62. Both
initial LRs, original pretrained fingerprint, source age statistics and
OpenCV runtime record match the pinned recipe; only the registered intensity
package differs from raw control. No target prediction file exists at this
witness. Startup predictions have substantial spread. Final selected metrics,
stability and the primary target comparison remain pending.

## Monitoring and final comparison

```bash
.venv/bin/python scripts/normalization_screen.py status
```

Outputs: `runs/stage04-normalization-v1/`; controller log:
`artifacts/normalization-screen-controller.log`; training log:
`runs/stage04-normalization-v1/logs/training.log`. Launch receipt and PID
start ticks guard against duplicate launches and stale process identities.

Maximum **20 epochs**, source-MAE patience **5**. Recent matched runs took
34–38 minutes; approximately **40–55 minutes** is a provisional estimate
allowing for normalization overhead and final verification. Early stopping
and shared-resource conditions affect duration.

Improved checkpoints are backed up to private W&B with optimizer, scheduler,
scaler and RNG state. The controller restores the final model, compares with
both saved references, restores the summary and independently reconstructs
all epochs, selection, metrics and eight paired group-bootstrap intervals.
Expected direct inventory: **53 payloads / five finished runs**, including
both reused model bundles. Final proof: `runs/stage04-normalization-v1/verification.json`.

The **single primary exploratory contrast** is target macro MAE, normalized
minus raw control **6.3763**. Target overall MAE and two source metrics against
raw are secondary; all four comparisons against style (target macro MAE
**5.6879**) are also secondary. The interval calculation conditions on fitted
checkpoints and omits seed/selection/adaptive-history uncertainty. Neither
source-health guards nor target results automatically promote more training.

This is an exploratory one-seed follow-up, with explicit differences from the
historical EfficientNet single-view recipe. No style+normalization combination,
CORAL/DANN, extra seed, full CV or later suite is launched. Public Git stores
aggregates only; radiographs and patient-level artifacts stay excluded.
