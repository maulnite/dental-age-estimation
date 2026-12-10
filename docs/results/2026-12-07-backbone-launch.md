# Backbone study background launch — 2026-12-07

**Completed at 2026-12-07 23:17 UTC.** See the [final study report](2026-12-07-backbone-study.md).
The text below preserves the original detached-launch snapshot.
This is a launch snapshot, not a final result or continuously updated status.

| Execution control | Frozen value |
| :-- | :-- |
| Launch time | 2026-12-07T19:35:09.811306+00:00 |
| Launch commit | [`a6692d1`](https://github.com/maulnite/dental-age-estimation/commit/a6692d16abee2f98609d25ef2a667dac5e703363) |
| Controller PID at launch | 1691348 |
| Training seed | 20260903 only |
| Coverage | Six frozen probes, six-model five-fold native comparison, four fold-0 head/target diagnostics |
| Reuse | Five completed EfficientNet folds, independently verified before reuse |
| New training | 25 native fold jobs + four diagnostics; no standalone screening or extra seed jobs |
| Resources | One GPU child at a time; four CPU threads; 20% CUDA allocator cap |
| Population | Frozen 1,727-image development cohort; historical holdout excluded |

At **2026-12-07T19:35:55.368849+00:00**, the active job was `probe-resnet50_imagenet`
([W&B run](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/7f0f0ee1)).
Queue counts at that snapshot: complete=1, queued=33, reused=5, running=1.

Read current progress from the project root:

```bash
.venv/bin/python scripts/status_backbone_study.py
```

The launcher has exited. Linux reports controller parent PID 1 and a separate
session; no assistant or open terminal is needed for continued execution.
Persistent status, logs, per-job provenance, predictions and checkpoints are
under `runs/backbone-study-single-seed-v1/`. Each completed job's W&B bundle is
acknowledged, downloaded and checksum-verified before progression. Partial or
invalid results stop the queue with their evidence preserved.

All 56 tests passed. All ten real-batch CUDA checks passed, with 3.17 GiB peak
allocation, real optimizer updates, bitwise checkpoint/prediction restoration,
and verified online backup. The original EfficientNet initialization, RNG and
epoch computation remain equivalent. A separate complete trainer smoke and
its nine-file cloud restore also passed. The ViT DINOv3 FP32 attention
compatibility exception is explicit in configs and the execution guide.

See the [frozen specification](../../configs/backbone-study.yaml),
[execution and recovery guide](../backbone-execution.md),
[preflight evidence](../../configs/backbone-preflight.json), and
[full study plan](../backbone-study-plan.md). Execution revision 2 preserves the first stopped attempt and recovers its exact
probe predictions without refitting; the CSV precision correction is recorded
in the frozen specification and experiment ledger. Final native OOF, probe and
diagnostic results will be reported separately after the queue completes.

A subsequent startup check at **2026-12-07T19:37:30.043144+00:00** confirmed actual native
fine-tuning: ResNet-50 fold 0 completed epoch 1 with
**80 optimizer updates**, and its best-checkpoint upload
was acknowledged before the epoch log. [Training run](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/d6401ef7).
The controller and GPU child remained alive; other users' GPU processes
were unchanged. Further training is left running in background.
