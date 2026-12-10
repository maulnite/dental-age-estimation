# ConvNeXt LR follow-up — background launch

The authorized two-job queue launched at **2026-12-10 06:36:36 UTC** from
clean Git **`4646b70`**. It runs in an independent Linux session; the launching
terminal has exited. This is a launch snapshot, not a completed experiment.

**Outcome:** both jobs and cloud verification subsequently completed at
06:54 UTC. See the [final report](2026-12-10-convnext-lr-followup.md); this
initial launch evidence is preserved.

**[Frozen protocol](../convnext-lr-followup.md) · [Specification](../../configs/convnext-lr-followup.yaml) · [DINOv3 W&B run](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/9b44322d)**

| Item | Launch evidence |
| :-- | :-- |
| Controller | PID 1916995, session 1916995, parent PID 1 |
| Process-start identity | Linux `/proc` start ticks `603100883` |
| First job | `lower-lr-convnext_tiny_dinov3-f0`, W&B `9b44322d` |
| Queued job | `lower-lr-convnext_tiny_imagenet-f0` |
| Family | Standardized diagnostic head/target; backbone LR 3e-5, head LR 2e-4 |
| Training control | Seed 20260903; development fold 0; max 20 epochs, patience 5 |
| Initial health | First epoch completed 82 real updates, five AMP skips, finite loss |
| Prediction variation | First epoch validation prediction std 11.7588 years, 327 unique outputs / 345 images |
| Checkpoint | Best/last files created; first W&B checkpoint upload acknowledged before next epoch |
| Original research | Completed native OOF results and old diagnostic controls preserved |

The first epoch's varying outputs show that training is running and has not
immediately reproduced the former constant-output failure. They do not establish
full-run stability, best MAE, final checkpoint quality or five-fold performance.
The validation MAE continues to select the checkpoint under the unchanged rule.

The two jobs execute sequentially. After each completes, the controller verifies
its configuration, frozen membership, numeric metrics, stopping/schedule and
local checksums, then downloads the W&B bundle and verifies its payload hashes.
The second job starts after the first verifies; both are compared with their
original equal-LR controls in a separate final summary. Any partial failure
stops the queue and preserves all evidence. Five-fold extension, extra seeds and
stage-08 training are outside this launch.

```bash
.venv/bin/python scripts/status_convnext_lr.py
```

Live durable records are under `runs/convnext-lr-followup-v1/`: `launch.json`,
`protocol.json`, `status.json`, `launch-verification.json`, `controller.log`,
per-job logs and model directories. These ignored files remain on this server;
Git stores this aggregate launch record. See the protocol for recovery details.

Before launch, all **72 tests passed**; CPU full-cosine and both real batch-16
CUDA optimizer parity checks passed. The technical preflight's three cloud
payload checksums match after download. No shared dependencies were changed.
