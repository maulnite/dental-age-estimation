# IIUM source-only LR intervention — running

**Completed update:** the [verified final report](2026-12-12-iium-lr-repair.md)
records completion at 17:13:09 UTC on 2026-12-12, selected epoch 20, source
MAE 3.1835 and target MAE 5.2965. Both recovery guards pass; all 37 restored
payloads/four cloud runs verify. The record below preserves the launch witness
and the information available at that time.

**One new training job is running in the background. Final scores and
recovery status are pending.** The completed failed IIUM model stays intact
as the control; this follow-up changes its backbone LR from **3e-5 to 3e-6**.

**[Frozen protocol](../iium-lr-repair-protocol.md) ·
[Specification](../../configs/iium-lr-repair.yaml) ·
[A100 preflight](../../configs/iium-lr-repair-preflight.json) ·
[Live W&B vvse0sii](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/vvse0sii)**

## Launch and controls

Launched **16:35:19 UTC / 23:35:19 WIB, 2026-12-12**, from clean Git
**`c535848`**. Controller PID/session **65542**, parent PID **1**; worker
PID **65565**. The detached session uses file-backed logs and will remain
running after this assistant turn. Do not invoke launch again to check it.

The original source-only trainer is unchanged. A recursive configuration
check allows exactly one scientific difference, backbone initial LR; the
head stays at 2e-4. Initialization restarts from the original external
pretrained weights, never the collapsed model. Source-only age statistics,
seed 20260903, dual-view geometry, augmentation, Huber loss, batch 16, AMP,
schedule, source-MAE selection and stopping rules remain matched.

IIUM folds 1–4 provide **1,074 training images**; IIUM fold 0 provides **270
source-validation images**. Only after source-only checkpoint selection,
score the same previously evaluated **75 FKG UB fold-0 images**. No historical
holdout, new training seed or FKG training job is included.

All **296 pre-execution tests** pass. The new CPU verifier was also rehearsed
against all six original control epochs and its 15 restored payloads.
The [preflight run ilsw2nuc](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ilsw2nuc)
passes batches 2/16, two real updates each, finite weights, both groups
changed, original initialization and bitwise serialized replay. Three
numeric preflight payloads were restored with matching hashes. Batch-16
peak allocated memory: **8.08 GiB**. Scientific training uses four CPU threads,
two workers, one GPU process and the 20% CUDA allocator cap.

## First-epoch witness

The [machine-readable startup witness](iium-lr-repair-launch-health.json)
confirms source-only epoch 1, a running cloud job and a **COMMITTED** first
checkpoint whose remote digest matches the local bytes.

| Source-validation measure | Epoch 1 |
| :-- | --: |
| MAE | **4.8954 years** |
| Prediction SD | **10.7090 years** |
| R² | 0.7452 |
| Successful optimizer updates | 62 |
| AMP skipped attempts | 6 |
| Recorded epoch computation | 103.0 seconds |

The initial prediction spread is substantial, compared with the old
IIUM epoch-1 control's SD 0.002176 years. This is an encouraging startup
observation; **final recovery and stability remain pending**. All model
tensors in the checkpoint are finite, and serialized AdamW counters equal
62. The first checkpoint contains the resumable training state; source age
statistics and initial backbone match the old control. No target prediction
file exists at the witness. Skipped attempts are preserved in the log;
successful-update counts can differ as the LR trajectories diverge.

## Monitoring and completion

```bash
.venv/bin/python scripts/iium_lr_repair.py status
```

Outputs: `runs/iium-lr-repair-v1/`; controller log:
`artifacts/iium-lr-repair-controller.log`; training log:
`runs/iium-lr-repair-v1/logs/training.log`. The launch receipt and process
start ticks guard against duplicate launches or stale PID identification.

Budget is maximum **20 epochs**, source-MAE patience **5**. The previous
IIUM run averaged 137.3 seconds per epoch, suggesting approximately **46
minutes for 20 epochs**, plus final backup/verification. This is an estimate;
early stopping and shared-resource conditions affect duration.

Each improved checkpoint is backed up to private W&B, including optimizer,
scheduler, scaler and RNG states. After training, the controller restores
the final model bundle, records paired comparisons with the saved control,
restores the comparative summary and independently verifies the complete
result. Final proof: `runs/iium-lr-repair-v1/verification.json`.

Source-validation MAE is the primary exploratory comparison. Descriptive
recovery requires both prediction SD ≥1 year and ≥0.5-year MAE gain over the
source-training median. Those guards do not change checkpoint selection or
start further training. Target results stay secondary. No radiographs are
uploaded, and patient-level artifacts remain excluded from public Git.
