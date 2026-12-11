# Stage 08D — grouped expert gating completed

**Cross-fitted sigmoid gating reaches screening MAE 2.4935 years**, versus
learned constant mixing **2.5127** and fixed 50/50 **2.4970**. The predeclared
primary sigmoid-minus-constant difference is **−0.0192 years**, conditional
grouped-bootstrap 95% CI **[−0.0549,+0.0179]**, crossing zero. The additional
benefit of age-dependent routing remains uncertain.

The secondary difference versus fixed 50/50 is only **−0.0035 years**,
CI **[−0.0407,+0.0304]**, also crossing zero. Fixed mixing remains a useful
simple reference. No global gate refit or winning-method promotion follows
from this screening.

**[W&B ellzar2c](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ellzar2c)
· [Frozen protocol](../stage08d-gating-protocol.md)
· [Specification](../../configs/stage08d-gating.yaml)
· [Independent verification](stage08d-gating-verification.json)**

![All expert-gating methods and conditional intervals](../assets/expert-gating.svg)

## Fixed inputs and grouped meta evaluation

This study reuses the [08C](2026-12-11-representation-screen.md) stretch-256
and dual-view-320 predictions for the same **345 development fold-0 images**.
The image experts were trained on the other **1,382 development images**.
Their seed remains **20260903**. No image model or additional seed was fitted.

Five stratified group meta folds contain **68/68/67/71/71** rows; all **341
near-duplicate candidate groups** stay indivisible. Original image fold zero
is unchanged. The assignment was frozen before fitting, with digest
`51d7e9b04e07f71686dace0ef759852ba2670eb253f3e092826a2236c3be903f`.
For each held meta fold, searches receive only the other four meta folds.
Inference receives the two expert predictions and their mean; true ages and
institution are not gate features.

Four fitted methods have fixed grids: constant weight (101 candidates),
predicted-age-bin weights with sparse-bin fallback/shrinkage, monotonic
sigmoid (744 candidates) and clipped linear routing (273 candidates). All
minimize training MAE with a declared exact-minimum tie rule. All seven
pipelines and the separate diagnostic hard oracle are retained.

## Complete results

| Method | MAE | RMSE | Macro MAE | 45+ macro MAE | Composite |
| :-- | --: | --: | --: | --: | --: |
| Stretch | 2.5871 | 3.7822 | 3.6212 | 7.1307 | 3.1042 |
| Dual-view | 2.5247 | 3.6160 | 3.3303 | 6.3074 | 2.9275 |
| Fixed 50/50 | 2.4970 | 3.6149 | 3.4254 | 6.6850 | 2.9612 |
| CF constant weight | 2.5127 | 3.6305 | 3.4351 | 6.6719 | 2.9739 |
| CF age-bin gate | 2.5499 | 3.6691 | 3.4830 | 6.7381 | 3.0165 |
| CF sigmoid gate | 2.4935 | 3.5853 | 3.3478 | 6.4077 | 2.9206 |
| CF linear gate | 2.4937 | 3.5818 | 3.3429 | 6.3942 | 2.9183 |

Sigmoid and linear routing have nearly identical overall MAE. The direct
dual-view expert retains lower macro and 45+ macro error; blending trades
some of that advantage for lower overall MAE. Composite is descriptive,
not a fitting objective. Age-bin routing underperforms both constant mixing
controls; the unfavorable result is preserved without re-tuning.

The label-using hard endpoint oracle has MAE **2.0453**. It is nondeployable,
uses true ages, and bounds hard selection between the two expert endpoints
only, not arbitrary blends. It is excluded from the deployable leaderboard,
primary comparisons and selection.

## All predeclared comparisons

The sigmoid-minus-constant comparison is the single primary. The other 14
are secondary and unadjusted; none is substituted as primary after scoring.

| Candidate − reference | Role | MAE difference | Conditional 95% CI |
| :-- | :-- | --: | :-- |
| CF age-bin gate − CF constant weight | secondary | +0.0371 | [+0.0147,+0.0617] |
| CF age-bin gate − Fixed 50/50 | secondary | +0.0529 | [+0.0245,+0.0846] |
| CF age-bin gate − Stretch | secondary | -0.0373 | [-0.1197,+0.0562] |
| CF age-bin gate − Dual-view | secondary | +0.0251 | [-0.0512,+0.1007] |
| CF sigmoid gate − CF constant weight | primary | -0.0192 | [-0.0549,+0.0179] |
| CF sigmoid gate − Fixed 50/50 | secondary | -0.0035 | [-0.0407,+0.0304] |
| CF sigmoid gate − Stretch | secondary | -0.0936 | [-0.1887,+0.0022] |
| CF sigmoid gate − Dual-view | secondary | -0.0312 | [-0.1051,+0.0406] |
| CF linear gate − CF constant weight | secondary | -0.0191 | [-0.0479,+0.0113] |
| CF linear gate − Fixed 50/50 | secondary | -0.0034 | [-0.0416,+0.0314] |
| CF linear gate − Stretch | secondary | -0.0935 | [-0.1924,+0.0080] |
| CF linear gate − Dual-view | secondary | -0.0311 | [-0.0960,+0.0292] |
| CF constant weight − Fixed 50/50 | secondary | +0.0157 | [-0.0044,+0.0374] |
| CF constant weight − Stretch | secondary | -0.0744 | [-0.1606,+0.0185] |
| CF constant weight − Dual-view | secondary | -0.0120 | [-0.0785,+0.0515] |

Intervals use **1,000 paired draws over 341 groups**, analysis seed 20260903.
Age-bin's two positive intervals indicate conditional deterioration versus
the mixing controls; secondary results lack a multiple-comparison adjustment.
All sigmoid/linear intervals cross zero. The primary point estimate improves
in **four of five meta folds**; the remaining fold worsens by 0.0312 years.

## Learned routing behavior

The learned constant dual fractions are **.51/.70/.52/.76/.57** across the
five held meta folds. Selected sigmoid parameters are:

| Held meta fold | Threshold | Temperature | Maximum dual fraction |
| :-- | --: | --: | --: |
| 0 | 31 | 20 | 1.00 |
| 1 | 30 | 10 | 1.00 |
| 2 | 30 | 15 | 1.00 |
| 3 | 30 | 10 | 1.00 |
| 4 | 32 | 10 | 1.00 |

This is broad routing around age 30, unlike the historical notebook's sharp
45-year switch. Three thresholds hit the frozen grid's lower boundary;
the grid was not expanded after seeing these results. No single deployment
threshold is inferred from these five fitted rules.

Across scored rows, sigmoid mean dual fractions are **.171/.345/.613/.834/.877**
for predicted-mean bins <18, 18–30, 30–45, 45–60 and 60+. Counts are
**51/179/69/41/5**; these are predicted-age bins, not true-age groups. The
small last bin especially limits interpretation of tail routing.

## Execution and independent verification

The detached CPU-only run completed **10:43:30 → 10:44:10 UTC on 2026-12-11**,
from clean frozen Git **`89911e5`**, process/session PID 12567. Fitting and
analysis took **0.43 seconds**; the remainder covered input checks, tracking
and cloud restoration. Four CPU threads and process-local CUDA exclusion
were used. W&B started before fitting. No shared package was replaced.

All **20 JSON rules** from the downloaded cloud artifact replay within
numerical tolerance. A separate scalar-loop implementation reproduces all
selected parameters, search curves, exact tie counts and held predictions.
All 35 meta-fold metric rows, 56 age/site subgroup rows, 20 gate-behavior rows,
the hard oracle and all 15 grouped intervals match independent calculations.

All **14 new + 48 parent payloads** have matching original/restored checksums;
all **six cloud runs are finished**. Sources match the recorded clean Git
snapshot. **177 pre-analysis tests passed**, including frozen-assignment
held-label perturbation, group isolation, exact ties, sparse-bin fallback,
synthetic age specialization and JSON rule replay.

Outputs: `runs/stage08d-expert-gating-v1/`. W&B bundle
`orieabyanm-brawijaya-university/orie-dental-age-estimation/stage08d-expert-gating-v1:v0`
is restored under `artifacts/restored/ellzar2c/`. Git contains aggregate
reports/figures/proof only, without patient-level predictions or images.

## Interpretation and next scope

This is **single-fold, validation-selected development screening**, not
five-fold image OOF or fully nested independent evaluation. Gate fitting
excludes direct held labels, but the image experts' checkpoints were selected
using this same fold. Conditional intervals omit fitting, prior selection
and seed uncertainty. Historical holdout remains excluded. The old notebook's
291-case/two-seed recipe and score are not claimed as exact reproductions.

Keep fixed 50/50, both image experts and the predeclared gates as references.
The planned next family is matched **08E five-fold single-view/dual-view**:
reuse both resolution-320 fold-0 runs, train folds 1–4 for both variants
(eight new jobs), and retain existing stretch OOF. Freeze that family before
training; 08D does not start it, later fusion or extra seeds automatically.
