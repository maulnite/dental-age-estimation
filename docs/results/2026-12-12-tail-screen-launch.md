# Guarded tail continuation — background launch

Launched **2026-12-12 07:30:14 UTC**, from clean scientific specification
commit `5a52bd8`. Controller PID/session **49712**, parent PID **1**;
the two-arm queue is independent of the interactive terminal.
[Launch witness](tail-screen-launch-health.json) was verified at 07:36:14 UTC.

The [frozen protocol](../tail-screen-protocol.md) runs exactly two five-epoch
fold-0 continuations from the same verified 08E dual-view base (`bb346444`):
LDS-only control, then LDS × mild-tail sampling treatment. Training seed is
**20260903** in both. All **252 pre-launch tests** pass. The
[A100 preflight](../../configs/tail-screen-preflight.json) and two-payload cloud
restore passed before launch, from clean implementation `b7d4d7b`.

| First-epoch health check | LDS-only control |
| :-- | --: |
| W&B run | [qfn5rhtv](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/qfn5rhtv) |
| Real optimizer updates / AMP skips | 86 / 1 |
| Validation images | 345 |
| MAE / RMSE, years | 2.7414 / 3.7505 |
| 45+ macro MAE, years | 6.4736 |
| Prediction SD, years | 12.9481 |
| All safety guards | Pass |
| Training + validation seconds | 211.68 |

These are startup diagnostics, **not final results**. The first epoch's
45+ macro MAE does not improve the unchanged base (6.3074); it would not meet
the ≥0.10-year acceptance gain. All five epochs still run under the frozen
selection/fallback rule. No specialist is declared successful at launch.

Both `tail-safe-checkpoint-qfn5rhtv:v0` and
`tail-first-checkpoint-qfn5rhtv:v0` are COMMITTED in W&B. The latter includes
the first-epoch model, optimizer, scheduler, AMP scaler and RNG states; its
remote file digest matches local `last.pt` at the witness time. SHA-256:
`3e587403f326515932bef92b0a7adbca746bc0cba1f96c07b74f9875d62f7c4f`.
The versioned cloud checkpoint remains pinned while local `last.pt` advances.

The second arm is queued, not concurrent. The controller will restore both
final model bundles, aggregate conditional comparisons and run the independent
CPU verifier automatically. Private fold-correct CAM panels are generated
after each arm's final accepted/fallback decision and excluded from uploads.
No historical holdout, extra seed, or full five-fold specialist queue is used.

Current estimate: **40–50 minutes total from launch**, including evaluations,
backup and verification; this is an estimate from the first measured epoch
and can change with I/O or shared-server load.

```bash
.venv/bin/python scripts/status_tail_screen.py
tail -n 20 artifacts/tail-screen-controller.log
```

Output: `runs/stage08g1-tail-screen-v1/`. Durable job logs are in its
`logs/` subdirectory. On failure, preserve partial outputs and inspect the
existing controller before any new launch.
