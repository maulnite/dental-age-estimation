# Low-LR ConvNeXt five-fold continuation — background launch

The authorized queue launched at **2026-12-10 07:49:30 UTC** from clean Git
**`fc654e4`**, in an independent Linux session. The launching terminal exited;
the durable controller remains running. This is an initial health snapshot,
not a final OOF score.

**Outcome:** the queue subsequently completed at **09:01:48 UTC**. All eight
new folds and the final OOF/summary bundles finished and passed cloud restore
verification. See the [final results](2026-12-10-convnext-lr-fivefold.md);
this initial launch snapshot is preserved.

**[Protocol](../convnext-lr-cv-protocol.md) · [Frozen specification](../../configs/convnext-lr-cv.yaml) · [Reuse verification](../../configs/convnext-lr-cv-reuse.json) · [First W&B run](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/bd70cdf6)**

| Item | Launch evidence |
| :-- | :-- |
| Controller | PID/session 1930429; parent PID 1 |
| Process identity | Linux start ticks `603538261` |
| First new job | DINOv3 fold 1, PID 1930461, W&B `bd70cdf6` |
| Reused results | DINOv3 `9b44322d`, ImageNet `a36f8639`, both fold 0 |
| New training | DINOv3 folds 1–4, then ImageNet folds 1–4; eight jobs total |
| Common recipe | Backbone LR 3e-5, head LR 2e-4, same standardized head/target |
| Randomness | One training seed, 20260903; frozen development groups/folds |
| First epoch | 82 real optimizer updates, five AMP skips, finite loss |
| First prediction variation | Std 9.7990 years, 336 unique predictions across 348 validation images |
| Checkpoint | Best/last files created; epoch-1 W&B checkpoint upload acknowledged |
| Checks | 84 tests passed; both old folds revalidated, all 20 restored payload hashes match |

The training implementation is unchanged from the completed low-LR runs.
Fold-1 target mean/std uses its 1,379 training images only. Variable early
predictions demonstrate a functioning training path, not final stability or
accuracy. The current family compares both backbones within the same low-LR
recipe; equal-LR validation controls for folds 1–4 are outside this budget.

Each job must complete numerical/config/source/membership/stopping checks and
downloaded W&B payload verification before the next job. The controller then
publishes two complete 1,727-image OOF bundles and a matched aggregate report,
also cloud-restored and verified. No ensemble or additional training seed is
launched automatically. Existing GPU users' processes remain untouched.

```bash
.venv/bin/python scripts/status_convnext_lr_cv.py
```

Authoritative live files stay in `runs/convnext-lr-fivefold-v1/`: `status.json`,
`launch.json`, `protocol.json`, `launch-verification.json`, `controller.log` and
per-job logs. Final artifacts appear under `aggregates/<model>/` and
`aggregate/`. These ignored files remain in this project on the server;
Git stores source, protocols and aggregate research records.
