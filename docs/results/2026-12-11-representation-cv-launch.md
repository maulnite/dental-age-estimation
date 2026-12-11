# Stage 08E · detached five-fold launch

**Running, not a completed scientific result.** The queue launched on
**2026-12-11 at 11:13:59 UTC** from clean Git **`8014413`**. It continues
the [frozen matched representation protocol](../representation-cv-protocol.md)
on the 1,727-image development cohort, training seed **20260903**.

| Work | State at launch verification |
| :-- | :-- |
| Letterbox-320 fold 0 | Reused `d692a52a`; all ten restored payloads rehashed |
| Dual-view-320 fold 0 | Reused `bb346444`; all ten restored payloads rehashed |
| Letterbox-320 fold 1 | Running: [W&B 60955e11](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/60955e11) |
| Remaining new work | Dual-view fold 1; letterbox and dual-view folds 2, 3, 4, sequentially |

Each of the two representations will cover all five frozen folds. The
primary comparison remains dual-view minus letterbox at the same 320 × 640
input size. Batch 16, standardized head/target, two-group low-LR AdamW,
augmentation, stopping rule and 20-epoch ceiling remain unchanged from 08C.
There is no new seed, specialist, holdout evaluation or learned fusion.

## Verification before launch

- **191 tests pass**, including a complete synthetic export through the
  independent final verifier, without training or remote writes.
- The entire 08E training-function AST matches 08C; **35 global helper
  bindings** are identical apart from the stage scope.
- All **ten resolved scientific recipes** match their respective 08C recipes;
  both fold-0 resolved configs remain exactly unchanged.
- The clean-source [reuse audit](../../configs/representation-cv-reuse.json)
  verifies 20 restored fold-0 model payloads plus 16 existing global OOF
  payloads, manifest identity, runtime packages and historical source bytes.
- The original GPU preflight remains applicable: batch-16 peak allocated
  memory **4.22 GiB** for letterbox and **7.98 GiB** for dual-view, with real
  updates, both parameter groups changed and exact checkpoint replay.
- All four input cloud runs were independently checked as `finished`.

Implementation was committed at `fd1ea91`; the pinned audit and final spec
were committed at `8014413` before launch. Frozen parents and completed
results were preserved. No radiographs were uploaded to Git or W&B.

## First new job health

At **11:16:43 UTC**, letterbox fold 1 had completed its first epoch on
**1,379 training / 348 validation images**:

| Check | Verified value |
| :-- | :-- |
| Real optimizer updates | 83 |
| AMP skipped steps | 4; optimizer did update |
| Prediction standard deviation | 5.8965 years, nonconstant |
| Unique predictions | 300 / 348 |
| Metrics and training loss | Finite |
| Measured epoch computation | 41.60 seconds, excluding subsequent backup wait |
| Source provenance | Clean `8014413`, seed 20260903, fold 1 |
| Cloud backup | `server-checkpoint-60955e11:v0`, epoch 1, **COMMITTED** |

The printed epoch record follows the synchronous checkpoint acknowledgment.
This is technical launch evidence; the first epoch is not a selected model
or final OOF score. The immutable checkpoint version was also read through
the W&B API. The full local receipt is in ignored
`runs/stage08e-representation-fivefold-v1/launch-health-pinned.json`.

## Background process and recovery

Controller **PID/session 19435**, parent **PID 1**, runs independently of this
chat. Its start ticks are recorded in `launch.json`; the first worker's
identity is recorded in `status.json`. The queue waits for sufficient GPU
memory and a clean Git tree at job boundaries, backs up improvements,
restores every completed model bundle, publishes two OOFs and seven fixed
methods, and independently verifies the final report before marking complete.

```bash
.venv/bin/python scripts/status_representation_cv.py
tail -n 20 runs/stage08e-representation-fivefold-v1/controller.log
tail -n 20 runs/stage08e-representation-fivefold-v1/logs/letterbox_320-f1.log
```

Use the active job's log name after it advances. Inspect the existing queue;
do not start a duplicate or overwrite partial results. All data, checkpoints,
individual predictions and process receipts stay in ignored project storage.
The complete eight-job continuation is estimated at **3–4 hours**, conditional
on I/O and shared GPU availability. Later 08F work remains separate.
