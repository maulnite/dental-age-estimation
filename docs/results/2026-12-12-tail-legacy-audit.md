# Historical 08G / 08G.1 audit

Completed 2026-12-12, without new fitting or holdout access. Numeric proof:
[`tail-legacy-audit.json`](../../configs/tail-legacy-audit.json).
[W&B 1mog0or8](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/1mog0or8)
contains five numeric payloads; all five downloaded SHA-256 values match.
All 15 historical 08G.1 checkpoint hashes match the earlier recovery pins.
The original notebooks and completed server experiments remain unchanged.

| Verified finding | Interpretation |
| :-- | :-- |
| 08G OOF MAE 5.3901; fold 4 MAE 14.1216, R² −0.2447, prediction SD 0.00235 years | Fold 4 predictions are almost constant |
| Historical backbone LR already 3e−5 in both notebooks | A presumed earlier backbone LR of 2e−4 does not explain this failure |
| 21/25 Stage B epochs satisfy 08G.1 safety guards | Most continuation epochs avoided the collapse guard |
| 0/25 epochs are both safe and improve the historical tail metric by ≥0.10 years | The specialist acceptance criterion was never met |
| Accepted specialists: 0/5; final/base model tensors identical in every fold | Fallback is real, including the saved checkpoints |
| Staged OOF MAE 2.9358 equals base OOF MAE | This result does not establish successful tail specialization |
| 15 historical CAM case records match their held folds and final/fallback choices | Metadata and static checkpoint lookup are fold-correct |

Both historical tail metrics include **30–45, 45–60 and 60+**, despite the
sampling boost being centered at age 45. The new screen explicitly targets
**45+ macro MAE**. These objectives must not be treated as identical.

The historical selection order is: choose the lowest-score **safe** epoch,
then accept it only if its tail gain reaches 0.10. The audit replays this
order for all five folds. The selected gains in the historical 30+ metric
are −0.1513, −0.3033, +0.0276, +0.0858 and −0.0996 years. None passes.
The largest unrestricted gain, +0.3356 in fold 2, occurs at an unsafe epoch.

The cause of the original collapse remains **unestablished**. Historical
histories lack optimizer-update and AMP-skip counters. Tail oversampling,
numerical instability and other mechanisms are hypotheses, not demonstrated
causes. The recovered numeric output bytes are pinned; the exact Kaggle
kernel version that produced them is not established by this audit.

Historical Grad-CAM source sets `CHECKPOINT_PATHS[fold] = final_path` and
loads that fold's final model. The audit checks source and case membership;
it does not replay the historical CAM pixels or validate anatomical claims.
Original case selection used errors/disagreement and was illustrative.
New private CAM cases use a fixed hash rule independent of prediction error.

The first audit attempt, W&B `mbkaetcs`, failed at a static source assertion
that incorrectly assumed a different checkpoint-map variable name. It did
not train a model. Commit `b9f676c` corrected the assertion against actual
notebook source and added two tests. The failed record/log was preserved;
the separate successful audit is `1mog0or8` / `tail-legacy-audit-v2:v0`.

Next: the bounded [matched continuation protocol](../tail-screen-protocol.md).
