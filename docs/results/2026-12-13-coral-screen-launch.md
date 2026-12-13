# Stage 04 CORAL UDA — detached launch

Launched **2026-12-13T05:59:41.737330+00:00** from clean source `44a8364`, seed **20260903**.
Exactly one IIUM → FKG UB job. **[W&B vep5ww91](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/vep5ww91)** ·
[Protocol](../coral-screen-protocol.md) · [Resolved spec](../../configs/coral-screen.yaml) ·
[Restored preflight](../../configs/coral-screen-preflight.json) ·
[Startup witness](coral-screen-launch-health.json).

## Registered comparison

Add two-view covariance alignment to the completed **style** control `8hxdeato`;
raw `vvse0sii` is secondary. CORAL coefficient 0.10, unbiased FP32 covariance of
native global/local features, mean across views. Original external-pretrained
restart and all existing source recipe/selection controls are preserved.
Normalization is not combined. This adapts the historical Notebook 04 method
to the current dual-view ConvNeXt model and frozen population; relative loss
scale versus historical raw-age Huber is explicitly different.

Supervised training: 1,074 IIUM images, source validation 270. Adaptation:
**308 FKG UB images from folds 1–4**, physically reduced to
`sample_id,image_path,group_id`; ages/bins are absent from the training input.
Evaluation: 75 FKG fold 0 images, group-disjoint from all training roles.
Only source-validation MAE selects the checkpoint. Evaluation images/labels
are not used in training, and target scores are created only after selection.
The target remains previously evaluated development data, not a fresh test.

## Verified first epoch

| Check | Observed |
| :-- | --: |
| Source validation MAE | 5.9422 years |
| Source prediction SD | 10.3022 years |
| Real AdamW updates | 62 |
| AMP skips | 6 |
| Source age loss, standardized | 0.18026573 |
| Raw mean-view CORAL loss | 0.01905664 |
| Weighted CORAL contribution | 0.00190566 |
| Total training loss | 0.18217140 |
| Target exposures / unique images | 540 / 308 |
| Target iterator restarts | 1 |
| Epoch computation | 112.8 s |

First checkpoint v0 is **COMMITTED** in W&B. Its remote digest matches the
checked bytes; weights are finite, saved AdamW counters equal 62, both
initial learning rates match 3e-6/2e-4, and the original backbone fingerprint
and source standardization match style. Checkpoint SHA256:
`26662ed9597354f91e6580a3162e204fa92245b1d5955e146de59d49e1537340`.

Both controller and worker identities were checked with PID plus process
start ticks. Controller PPID 1, detached session ID 86456;
controller PID 86456, worker PID 86479.
No target-evaluation predictions exist at the witness. This establishes a
healthy startup, not a final CORAL result or evidence of improved transfer.

## Validation and continuation

All **358 tests** pass. Finished A100 preflight `cj2blnwm` has four numeric payloads
restored/rehashed from W&B. At source batches 2/16 + target 8, the zero-weight
path produces bitwise identical model/optimizer/scaler/CPU+CUDA RNG state to
original style after two successful updates. Nonzero CORAL gradients and
state changes, independent covariance arithmetic, finite weights and serialized
replay pass. Peak allocated memory 11.81 GiB, within the 20% allocator cap.
Technical weights are discarded. No radiographs were uploaded.

Training stays in the background: max 20 epochs, patience 5, one seed/job.
It automatically restores the final model, builds eight paired comparisons
(primary: target macro MAE versus style), restores the summary and independently
reconstructs all epochs/selection/exposure/metrics/checkpoint counters on CPU.
Final results remain pending. No extra seed, full CV, DANN, normalization
combination or historical holdout evaluation is launched.

```bash
.venv/bin/python scripts/coral_screen.py status
```

Local private artifacts: `runs/stage04-coral-v1/`;
training log: `runs/stage04-coral-v1/logs/training.log`;
receipt: `artifacts/coral-screen-launch.json`.
Inspect the existing process; do not relaunch it.
