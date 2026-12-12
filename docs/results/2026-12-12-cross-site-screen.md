# Source-only cross-site screen — completed

**FKG-trained dual-view learns its source cohort and loses accuracy on IIUM.
The IIUM-trained model is already nearly constant on IIUM source validation.**
The second direction is therefore a source-model failure; its target score
does not establish a learned model's transfer performance.

Both registered jobs and the independent pipeline verification completed at
**12:51:43 UTC (19:51:43 WIB), 2026-12-12**, approximately **29 minutes
40 seconds** after launch. FKG training ran 20 epochs, selecting epoch 15;
IIUM training stopped after six epochs, selecting epoch 1. Across 26 epochs
there were **802 real optimizer updates and six AMP skips**. Seed: **20260903**.

All **277 pre-launch tests** and the A100 preflight passed. Independent
verification confirms the frozen source-only protocol, checkpoint selection,
predictions and artifacts. It does not assert that both models learned a
useful age representation. No historical holdout or new training seed was used.

**[Frozen protocol](../cross-site-screen-protocol.md) ·
[Launch witness](2026-12-12-cross-site-launch.md) ·
[Independent proof](cross-site-verification.json) ·
[W&B summary ub4ihaxg](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ub4ihaxg)**

![Source learning and near-constant IIUM predictions](../assets/cross-site-source-learning.svg)

## Direction-specific outcomes

All errors are in years. Checkpoint selection uses source validation only;
the held target fold is scored afterwards. The source-prior baseline is the
median age of source training rows, never the target median.

| Direction | Train / source val / target n | Selected / completed epoch | Source MAE | Target MAE | Target macro MAE | Target median macro MAE |
| :-- | :-- | :-- | --: | --: | --: | --: |
| FKG UB → IIUM | 308 / 75 / 270 | 15 / 20 | 2.2762 | 4.8875 | 5.9495 | 18.9275 |
| IIUM → FKG UB | 1,074 / 270 / 75 | 1 / 6 | 10.2570 | 9.7021 | 13.7362 | 14.1358 |

| Direction | Source prediction SD | Target prediction SD | Target RMSE | Target bias | Target R² |
| :-- | --: | --: | --: | --: | --: |
| FKG UB → IIUM | 13.4851 | 12.0941 | 6.4244 | +0.8666 | 0.7721 |
| IIUM → FKG UB | 0.002176 | 0.002150 | 13.6871 | −1.5367 | −0.0127 |

The selected IIUM checkpoint predicts approximately **22.52 years** across
very different true ages: source predictions span only **22.5118–22.5255**,
target predictions **22.5084–22.5187**. Its source R² is **−0.2384**, and
the final epoch's source prediction SD is exactly zero in the saved AMP
inference outputs. This near-constant behavior appears on source validation
from epoch 1; it precedes target scoring. IIUM has 406 real optimizer updates
and two AMP skips. The underlying cause remains **unestablished**; no FP32
or feature-level collapse audit was performed in this status check.

The FKG model has source MAE **2.2762**, versus its source-median baseline
**9.7000**. On IIUM, model MAE is **4.8875**, versus source median **10.2596**.
The source-to-target increase of **2.6114 years** is descriptive: institution,
age distribution, sample size and case mix differ together. The reverse
direction's smaller target than source error is not evidence of successful
transfer, given its near-constant predictions.

## Conditional target comparisons

Predeclared co-primary comparisons are direction-specific target macro MAE
minus source-median macro MAE. Both below-zero intervals are preserved, even
for the failed IIUM model. A different constant age prior can outperform a
median baseline on another population without learning image-specific age.

| Direction | Macro MAE difference | Conditional 95% CI | Overall MAE difference | Conditional 95% CI |
| :-- | --: | :-- | --: | :-- |
| FKG UB → IIUM | −12.9780 | [−13.7779, −12.1198] | −5.3721 | [−6.5618, −4.3069] |
| IIUM → FKG UB | −0.3996 | [−0.5282, −0.2392] | −1.0899 | [−1.7057, −0.4102] |

Absolute target MAE intervals are **[4.3976,5.3751]** and **[7.7022,12.0458]**,
respectively. Bootstrap uses 1,000 paired whole-group draws; all 1,000 overall
draws and 998 macro draws per direction are valid. Macro draws missing an
observed target age bin are excluded. Intervals are unadjusted and conditional
on fitted predictions; they omit training, selection and seed uncertainty.
They do not establish clinical reliability or a causal site effect.

## Age support

FKG fold 0 contains no 60+ cases; the IIUM target has eight. Macro results
therefore average five observed bins on FKG and six on IIUM. On the common
observed bin set (0–10, 10–18, 18–30, 30–45, 45–60), the FKG model's macro
MAE increases from **2.6606** on source validation to **5.2454** on 262 IIUM
target rows. This remains a descriptive bin-supported comparison, not exact
age matching. All-row metrics, including the eight 60+ target rows, are retained.

| Target age bin | FKG → IIUM n | FKG → IIUM MAE | IIUM → FKG n | IIUM → FKG MAE |
| :-- | --: | --: | --: | --: |
| 0–10 | 9 | 3.0300 | 15 | 15.0192 |
| 10–18 | 26 | 5.2901 | 6 | 8.7147 |
| 18–30 | 136 | 3.0400 | 36 | 1.6873 |
| 30–45 | 63 | 7.1242 | 9 | 13.5077 |
| 45–60 | 28 | 7.7426 | 9 | 29.7522 |
| 60+ | 8 | 9.4700 | 0 | — |

## Verification, artifacts and next decision

All **41 local/restored payload hashes** match; all **four W&B runs** finished.
The independent verifier reconstructs all 26 source epochs, stopping and
checkpoint selection, source-only normalization/median, split identities,
target/subgroup/common-bin metrics and grouped intervals. Selected checkpoint
hashes remain unchanged during target inference; serialized target predictions
replay bitwise. The target-scoring timestamps follow immutable source-only
selection. The status check rechecked every local/restored payload hash.

| Bundle | W&B run | Payloads |
| :-- | :-- | --: |
| Technical preflight | `hkteq6a2` | 3 |
| FKG-only model | [ya11ff8z](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ya11ff8z) | 15 |
| IIUM-only model | [gjk9bhnb](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/gjk9bhnb) | 15 |
| Bidirectional summary | [ub4ihaxg](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ub4ihaxg) | 8 |

Aggregate/verification source is clean commit `b7b86ca`; launch specification
is `2f9baa4`. Both models started at the same externally pretrained backbone,
with zero regression heads and source-training age statistics. No mixed-site
fine-tuned weights initialized them. Checkpoints and individual predictions
remain in ignored runs/private W&B; no radiographs were uploaded.

This is single-fold exploratory screening conditional on a pipeline previously
selected using mixed-site development data, not a pristine external evaluation.
The original notebook, prior 08E/08F results and frozen configs remain unchanged.
The next useful step is a technical audit of the saved IIUM model in FP32 and
its features before interpreting domain-adaptation experiments. No retraining,
rescue settings, additional seed or later suite was launched by this check.

**Counter erratum, 2026-12-12:** the saved IIUM history has 66 updates/two
skips at epoch 1 and 68/zero at each of epochs 2–6: **406 updates/two skips**.
The initial prose incorrectly assigned 404/four to IIUM. FKG totals are
396/four, leaving the original verified combined 802/six unchanged. This
corrects the report only; original run artifacts and verification are intact.
The subsequent [saved-checkpoint audit](../cross-site-collapse-audit-protocol.md)
was authorized separately; the paragraphs above describe the screen's status
at completion.

**Subsequent result:** the [completed saved-checkpoint audit](2026-12-12-cross-site-collapse-audit.md)
confirms that FP32 inference preserves the IIUM failure and localizes strong
variation shrinkage in the late backbone. Original checkpoints and scores
remain intact; no rescue training has started.
