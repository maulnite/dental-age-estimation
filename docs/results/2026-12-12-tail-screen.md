# Matched guarded tail continuation — completed

**Neither continuation qualifies for acceptance.** Both final models fall
back to the unchanged 08E dual-view base. This is a completed negative
screening result; there is no accepted tail specialist.

The detached queue completed at **07:58:16 UTC on 2026-12-12**, approximately
**28 minutes** after launch. Both arms ran all five epochs on development
fold 0 (345 images / 341 groups), with seed **20260903**, from the identical
base checkpoint. Across ten epochs there were **868 real optimizer updates
and two AMP skips**. All predictions remained finite and nonconstant.

The [frozen protocol](../tail-screen-protocol.md),
[launch witness](2026-12-12-tail-screen-launch.md),
[independent verification](tail-screen-verification.json) and
[W&B summary zq4odem6](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/zq4odem6)
record the configuration, lineage and outcome. All 252 pre-launch tests and
the A100 preflight passed. Aggregate/verification source commit: `b45cf63`.

## Candidates and fallback

Candidate means the best **safe** epoch by the frozen weighted score.
It is accepted only after a further ≥0.10-year improvement in 45+ macro MAE.
Positive tail gain below means improvement over the unchanged base.

| Model | Candidate epoch | MAE | 45+ macro MAE | Tail gain | Decision |
| :-- | --: | --: | --: | --: | :-- |
| Unchanged base | Original 08E epoch 16 | 2.5247 | 6.3074 | — | Reference |
| LDS-only candidate | 3 | 2.6261 | 6.3455 | −0.0380 | Reject; return base |
| Mild-tail candidate | 4 | 2.6421 | 6.6285 | −0.3211 | Reject; return base |

Each arm has four safe epochs, but **zero safe epochs meeting the tail-gain
threshold**. There is no prediction collapse: the ten prediction SD values
range from 12.5058 to 13.3173 years.

| Arm | Epoch | MAE | 45+ macro MAE | Safe |
| :-- | --: | --: | --: | :-- |
| LDS-only | 1 | 2.7414 | 6.4736 | Yes |
| LDS-only | 2 | 2.6056 | 7.6158 | No |
| LDS-only | 3 | 2.6261 | 6.3455 | Yes |
| LDS-only | 4 | 2.6058 | 6.5965 | Yes |
| LDS-only | 5 | 2.5714 | 6.8588 | Yes |
| Mild-tail | 1 | 2.5857 | 6.7875 | Yes |
| Mild-tail | 2 | 2.5541 | 6.9449 | Yes |
| Mild-tail | 3 | 2.7916 | 6.0762 | No |
| Mild-tail | 4 | 2.6421 | 6.6285 | Yes |
| Mild-tail | 5 | 2.6072 | 6.8027 | Yes |

Mild-tail epoch 3 has a tail gain of **0.2312 years**, but its overall MAE
**2.7916** exceeds the frozen safety limit **2.7747** (base +0.25).
It therefore cannot be promoted. The threshold and selection order were
not changed after observing results. All epoch predictions and the rejected
best-safe candidates remain backed up in the private model bundles.

After fallback, **all three guarded prediction vectors are identical**:
MAE **2.5247**, RMSE **3.6160**, macro MAE **3.3303**, 45+ macro MAE **6.3074**.
The primary guarded mild-tail minus guarded LDS-only difference is exactly
zero; its conditional bootstrap interval is [0,0]. All six comparisons
likewise equal zero because they compare identical fallback outputs.
These intervals do **not** establish equivalence of the trained candidates
or prove that tail sampling has no effect.

## Intervention and private CAM checks

The treatment was applied: expected training sampling mass at age 45+
increased from **25.16% to 31.58%**, while effective sample size fell from
**1,110.36 to 937.16**. Sampler weights use training ages only. These changes
confirm the intervention; they do not establish why it failed the guards.

Both arms produced private two-branch Grad-CAM panels on the same **12
hash-selected held-fold cases**. All 12 global and all 12 local maps are
nondegenerate in each arm. Since both final checkpoints are the same base,
their aggregate CAM statistics are also identical. Mean border mass is
38.25% global / 42.50% local; mean central mass is 24.31% / 26.91%.
These descriptive fractions are not anatomical segmentation or causal
evidence. Panels/case metadata remain in ignored `runs/.../private-cam/`;
no radiographs were uploaded. The verifier checks fold membership and
aggregate consistency but does not independently regenerate CAM pixels.

## Verification and interpretation

The independent CPU verifier reconstructs all ten epoch metrics, guards,
selection/fallback decisions, sampler weights, six conditional intervals
and subgroup tables. Accepted checkpoint tensors equal the original base;
serialized prediction replays match. All **59 new/parent payloads** restore
with matching hashes, and all **six W&B cloud runs** finished. A subsequent
status check also rechecked all 59 local/restored payload hashes.

| Output | W&B run | Restored payloads |
| :-- | :-- | --: |
| Reused base | `bb346444` | 10 |
| Historical audit | `1mog0or8` | 5 |
| Technical preflight | `xo8gee14` | 2 |
| LDS-only model bundle | [qfn5rhtv](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/qfn5rhtv) | 16 |
| Mild-tail model bundle | [b7sxdykr](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/b7sxdykr) | 16 |
| Guarded summary | [zq4odem6](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/zq4odem6) | 10 |

This is single-fold, validation-selected screening, not a five-fold OOF or
confirmatory result. Only 45 held-fold images are age 45+, including eight
age 60+; uncertainty from training, selection and seeds is not estimated.
No historical holdout was evaluated. The original notebook sources, completed
08E/08F records and their full OOF scores remain unchanged.

These settings have **no promotion to full specialist CV** from this screen.
The fixed global+dual 50/50 **OOF MAE 2.6805** remains the earlier full-CV
reference; it is a different evaluation population from the fold-0 numbers
above. No new training or additional seed was launched by the status check.
