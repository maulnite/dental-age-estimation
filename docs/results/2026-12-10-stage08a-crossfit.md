# Stage 08A cross-fitted scalar weights — completed

**Learning a scalar ensemble weight produces only a small additional MAE gain.** CF-MAE reaches **2.7478 years**, versus fixed 50/50 **2.7593**. The predeclared primary difference is **−0.0115 years**, conditional paired group-bootstrap 95% CI **[−0.0301, +0.0069]**, crossing zero. CF-Composite reaches **2.7516**; its difference from fixed 50/50 also has a CI crossing zero. Neither establishes a robust improvement over the simpler fixed blend.

Both learned methods have slightly worse RMSE, macro age-bin MAE, composite score and 45+ macro MAE than fixed 50/50. These metrics show a tradeoff between pooled MAE and the other errors. All methods are retained; there is no score-selected deployment coefficient or next-stage launch.

**[W&B h0i6citq](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/h0i6citq) · [Frozen protocol](../stage08a-crossfit-protocol.md) · [Specification](../../configs/stage08a-crossfit.yaml) · [Aggregate verification](stage08a-crossfit-verification.json)**

![Cross-fitted scalar ensemble results](../assets/stage08a-crossfit.svg)

## Matched comparison

The inputs are the same low-LR ConvNeXt-Tiny DINOv3 and ImageNet OOF arrays as the [fixed branch](2026-12-10-stage08a-fixed.md). All **1,727 development images**, near-duplicate candidate groups, five folds and base training seed **20260903** remain unchanged. Each new method searches 101 float64 coefficients on the other four folds, then applies the chosen scalar to every image in the held fold.

`prediction = w × DINOv3 + (1 − w) × ImageNet`; no intercept, clipping, rounding, image routing or full-data refit. CF-MAE minimizes meta-training MAE; CF-Composite minimizes an equal average of meta-training MAE and macro age-bin MAE.

| Method | OOF MAE | RMSE | R² | Macro MAE | 45+ macro MAE | Composite |
| :-- | --: | --: | --: | --: | --: | --: |
| DINOv3 | 2.8154 | 4.2761 | 0.9087 | 3.7107 | 7.0195 | 3.2631 |
| ImageNet | 3.0250 | 4.3365 | 0.9061 | 3.7119 | 6.5670 | 3.3685 |
| Fixed 50/50 | 2.7593 | 4.1171 | 0.9153 | 3.5520 | 6.6129 | 3.1556 |
| CF-MAE | 2.7478 | 4.1300 | 0.9148 | 3.5712 | 6.7154 | 3.1595 |
| CF-Composite | 2.7516 | 4.1225 | 0.9151 | 3.5613 | 6.6669 | 3.1564 |

Composite = 0.5 × pooled MAE + 0.5 × macro age-bin MAE. The macro objective uses the six predefined age groups, each with equal weight irrespective of sample count. Optimizing it on meta-training rows does not guarantee an improvement on held rows.

## Predeclared comparisons

| Candidate − reference | Role | MAE difference | Conditional 95% CI |
| :-- | :-- | --: | :-- |
| CF-MAE − Fixed 50/50 | primary | -0.0115 | [-0.0301, +0.0069] |
| CF-MAE − DINOv3 | secondary | -0.0676 | [-0.1064, -0.0245] |
| CF-MAE − ImageNet | secondary | -0.2772 | [-0.3500, -0.2104] |
| CF-Composite − Fixed 50/50 | secondary | -0.0076 | [-0.0175, +0.0014] |
| CF-Composite − DINOv3 | secondary | -0.0638 | [-0.1121, -0.0123] |
| CF-Composite − ImageNet | secondary | -0.2734 | [-0.3387, -0.2140] |

The primary improvement over 50/50 is approximately **0.42%** of its MAE. All six comparisons were declared before fitting. The secondary intervals versus the individual bases exclude zero, conditional on these fitted predictions; this does not establish a robust improvement over the fixed blend or independent confirmation.

Intervals use **1,000 paired draws over 1,708 near-duplicate candidate groups**, RNG 20260903. They resample pooled MAE with selected weights and base predictions fixed, without refitting. They omit model/weight estimation, checkpoint/recipe selection and training-seed uncertainty. The secondary comparisons have no multiplicity correction. No composite, macro or tail confidence interval is claimed.

## Selected DINOv3 fractions and fold behavior

| Held fold | CF-MAE DINOv3 fraction | CF-Composite DINOv3 fraction | Fixed MAE | CF-MAE MAE | CF-Composite MAE |
| :-- | --: | --: | --: | --: | --: |
| 0 | 0.61 | 0.53 | 2.6851 | 2.6457 | 2.6733 |
| 1 | 0.66 | 0.58 | 2.8842 | 2.8803 | 2.8775 |
| 2 | 0.65 | 0.57 | 2.6596 | 2.6417 | 2.6465 |
| 3 | 0.66 | 0.58 | 2.6311 | 2.6296 | 2.6250 |
| 4 | 0.67 | 0.61 | 2.9349 | 2.9403 | 2.9345 |

CF-MAE learns DINOv3 fractions **0.61–0.67**; CF-Composite uses **0.53–0.61**. All ten searches have a unique exact minimum. These are five fold-specific meta-training coefficients per method, not a single deployment coefficient. No average or full-OOF optimum is selected for deployment.

CF-MAE improves MAE over fixed 50/50 in **four of five folds**, with a small deterioration in fold 4. CF-Composite improves MAE over fixed 50/50 in **all five folds**, but several differences are tiny and its pooled conditional interval still crosses zero. Fold count is descriptive, not five independent training-seed replications. Neither learned method beats DINOv3 on fold 0.

## Age and source tradeoffs

| Age bin | Images | Fixed MAE | CF-MAE MAE | CF-Composite MAE |
| :-- | --: | --: | --: | --: |
| 0–10 | 145 | 0.8612 | 0.8160 | 0.8368 |
| 10–18 | 164 | 1.5111 | 1.5185 | 1.5142 |
| 18–30 | 794 | 2.0707 | 2.0443 | 2.0548 |
| 30–45 | 400 | 3.6433 | 3.6175 | 3.6279 |
| 45–60 | 166 | 4.8518 | 4.8975 | 4.8738 |
| 60+ | 58 | 8.3739 | 8.5332 | 8.4600 |

Both learned methods reduce point-estimate error in the 0–10, 18–30 and 30–45 groups but increase it in 10–18, 45–60 and 60+. At 60+, CF-MAE reaches **8.5332** and CF-Composite **8.4600**, versus fixed **8.3739**. Thus the extra aggregate MAE gain does not solve the older-age error pattern. ImageNet alone still has the lowest 45+ macro MAE among these five methods.

| Source | Images | Fixed MAE | CF-MAE MAE | CF-Composite MAE |
| :-- | --: | --: | --: | --: |
| fkg_ub | 383 | 2.5050 | 2.4825 | 2.4918 |
| iium | 1344 | 2.8317 | 2.8234 | 2.8257 |

These are descriptive mixed-site subgroups, not cross-site transfer evaluations. They do not select a new routing rule, coefficient or search expansion.

## Execution and verification

The CPU-only run completed **11:46:32 → 11:46:53 UTC on 2026-12-10**, from clean Git **`6973eca`**. It fit ten scalar meta-parameters and ran **zero new image-model training jobs**, with no additional training seed. Four CPU threads and process-local disabled GPU visibility were used; no packages were replaced.

W&B artifact `orieabyanm-brawijaya-university/orie-dental-age-estimation/stage08a-crossfit-convnext-v1:v0` contains **12 numeric/provenance/report payloads**, all downloaded and SHA-256 verified. The two input OOF bundles and fixed-control bundle were rehashed: **30 parent payloads**, for **42 verified payloads across four bundles**. All four corresponding cloud runs are `finished`.

The independent verifier reconstructs all five candidate curves with a separate scalar loop, selected weights and held predictions, all metrics/fold/source/age tables and a separate group-difference bootstrap. All match. Split counts, disjoint groups, membership digests, source/spec hashes at the clean recorded Git commit and exact frozen cohort membership also match. All **113 pre-analysis tests** passed, including perturbing held ages while verifying unchanged weights, search curves and predictions for that held fold.

Local outputs: `runs/stage08a-crossfit-convnext-v1/`. Key files: `selected-weights.csv`, `meta-training-curves.csv`, `split-audit.json`, `oof_predictions.csv`, `metrics.json`, `fold_metrics.csv`, `subgroup_metrics.csv`, `paired-bootstrap.csv`, `config.json`, `provenance.json`, `checksums.json`, `result.json` and `status.json`. Downloaded bundle: `artifacts/restored/h0i6citq/`. Patient-level predictions and manifests remain out of Git.

## Limits and decision

Weight fitting excludes each held fold’s labels directly, but this is **not fully nested evaluation**: the other folds’ base OOF predictions may come from models trained on the current held fold. Base checkpoints were also selected with validation labels, and earlier development exploration informed the recipes. Cross-fitting here does not turn these inputs into an independent test. The historical holdout was already evaluated and remains excluded.

Keep fixed 50/50 as the simple ensemble reference. CF-MAE has the lowest pooled MAE point estimate in this limited comparison, while the incremental gain is small, uncertain and accompanied by worse RMSE/macro/tail results. CF-Composite does not improve the held pooled composite over fixed 50/50. There is no evidence here that extra scalar fitting clearly earns its complexity.

This completes the authorized two-model scalar branch of 08A. The historical three-model EfficientNet simplex, full-OOF optimistic search, stacking/age-aware gates, dual-view training and later multi-seed robustness were not run. Any next family needs its own frozen factors and matched controls; this run does not automatically authorize or justify heavier training.

**Subsequent comparison:** the separately frozen [three-model simplex branch](2026-12-10-stage08a-three-model.md)
completed at 13:30:06 UTC. It reaches MAE 2.7188, with a matched step-0.05 pair
at 2.7475 and a primary conditional interval crossing zero. This two-model
study and its artifacts remain unchanged; the later comparison reuses its
predictions without refitting.
