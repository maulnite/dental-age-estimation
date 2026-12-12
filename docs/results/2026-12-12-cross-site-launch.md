# Source-only cross-site screen — background launch

Launched **2026-12-12 12:22:00 UTC**, clean scientific specification
`2f9baa4`. Controller PID/session **55889**, parent PID **1**: the queue
continues independently of this interactive session.
[Launch witness](cross-site-launch-health.json) verified at 12:23:20 UTC.

Two registered directions run sequentially under the
[frozen cross-site protocol](../cross-site-screen-protocol.md):

| Direction | Source train | Source validation | Held target evaluation |
| :-- | --: | --: | --: |
| FKG UB → IIUM | 308 | 75 | 270 |
| IIUM → FKG UB | 1,074 | 270 | 75 |

Both use the dual-view DINOv3 architecture, seed **20260903**, maximum
20 epochs/patience 5. Each starts from the original external pretrained
weights; the mixed-site base is only an architecture/recipe reference.
Checkpoint selection and age standardization use source data only. The
opposite institution's held fold is scored only after immutable selection.
Historical holdout, additional seeds and automatic full CV are excluded.

## Pre-launch evidence

All **277 tests pass**, including 25 source-isolation, leakage, recipe,
selection, bootstrap and CPU training-loop checks. Clean implementation
`111cc70` passed [A100 preflight](../../configs/cross-site-preflight.json),
[W&B hkteq6a2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/hkteq6a2).
All three proof/audit/config payloads were downloaded and hashes verified;
the run finished before the proof was pinned.

Both source populations pass physical batches 2/8/16, with two real updates
and one AMP skip each. Backbone/head parameters change; initial heads predict
source-training means; serialized prediction replay is bitwise equal.
Initial backbone fingerprints match across directions, confirming the same
external pretrained starting point. Batch-16 peak allocation is **8.08 GiB**.
Technical weights were discarded; no target inference or scientific model
ranking occurred during preflight.

## First-epoch health

Active direction: **FKG UB → IIUM**;
[W&B ya11ff8z](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ya11ff8z).
The reverse direction is queued.

| Startup diagnostic | Value |
| :-- | --: |
| Epoch | 1 |
| Real optimizer updates / AMP skips | 18 / 2 |
| Source validation images | 75 |
| Source validation MAE / RMSE, years | 7.1461 / 10.5743 |
| Source prediction SD, years | 6.6386 |
| Source validation R² | 0.3955 |
| Training + source-validation seconds | 24.52 |
| Target predictions at witness time | Not created |

These are initial source-validation diagnostics, not final cross-site
performance. The source-only model is trained afresh; there is no inherited
mixed-site performance or target-selection result to report at startup.

Checkpoint `cross-site-checkpoint-ya11ff8z:v0` is **COMMITTED** in W&B, with
epoch-1 metadata recording `target_scored: false`. Its remote file digest
matches local `best.pt` at the witness time. SHA-256:
`be4e9c8b49592a2a2a0d9116be1770201cf6e2a81561a9820f0ee3f0cee42411`.
It contains model, optimizer, scheduler, AMP scaler and RNG states. The
versioned cloud artifact remains pinned as local best/last checkpoints advance.

The controller restores each finished 15-payload model bundle, creates the
eight-payload bidirectional summary and automatically runs the independent
CPU verifier. Final source/target metrics and intervals remain pending.
The first direction has fewer training rows than the second; its measured
epoch time alone is not a reliable total-duration estimate.

```bash
.venv/bin/python scripts/status_cross_site.py
tail -n 20 artifacts/cross-site-controller.log
```

Output: `runs/stage03-cross-site-dualview-v1/`; per-direction durable logs in
`logs/`. Inspect the existing queue on failure and preserve partial runs.
No radiographs are committed or uploaded. Training does not automatically
expand from these results into the historical six-view or domain-adaptation suite.
