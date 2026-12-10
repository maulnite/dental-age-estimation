# Stage 08B calibration, stacking and predicted-age gating — completed

**The predeclared logistic gate reaches OOF MAE 2.7459 years**, versus fixed 50/50 **2.7593**. Its primary difference is **−0.0133 years**, conditional paired group-bootstrap 95% CI **[−0.0229, −0.0047]**, below zero. The point-estimate gain is small, approximately **0.48%**, with lower MAE on all five folds.

**None of the six new methods beats the existing three-model simplex MAE of 2.7188.** Predicted-age weights reach 2.7436; the two nonlinear HGB stackers worsen pooled MAE relative to fixed 50/50. Affine calibration improves older-age error at a cost to overall MAE. All methods are retained; no score-selected model is promoted or refitted globally.

**[W&B 0n946w7h](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/0n946w7h) · [Frozen protocol](../stage08b-smart-protocol.md) · [Specification](../../configs/stage08b-smart.yaml) · [Aggregate verification](stage08b-smart-verification.json)**

![Stage 08B results](../assets/stage08b-smart.svg)

## Controlled meta-level comparison

The same **1,727 development images**, historically verified five grouped folds, base OOF arrays and training seed **20260903** remain unchanged. Existing eight control pipelines are reused without refitting. The intervention is the fusion/calibration rule; there is no new image-model training. EfficientNet retains its different native-head/common-LR recipe from the standardized-head/low-LR ConvNeXt pair.

Each held fold uses meta models fitted on the other four folds only. Inputs are the DINOv3/ImageNet predictions, their mean, signed difference and absolute disagreement; three-model HGB additionally receives EfficientNet prediction. Affine/Huber receive only the mean. Targets, true age bins, source, IDs, groups and fold indices never enter the feature matrix.

Predicted-age weights route using predicted mean age, with 101 candidate weights, minimum bin count 40 and shrinkage n/(n+100) toward the learned meta-training global weight. Logistic regression uses train-only StandardScaler statistics and predicts the probability that DINOv3 has strictly lower error (exact training error ties select ImageNet). Both HGB variants use the same seed in all folds, 250 fixed iterations and no internal early stopping. All remaining parameters/defaults were frozen before fitting.

## New methods and strong references

| Method | OOF MAE | RMSE | R² | Macro MAE | 45+ macro MAE | Composite |
| :-- | --: | --: | --: | --: | --: | --: |
| Fixed 50/50 | 2.7593 | 4.1171 | 0.9153 | 3.5520 | 6.6129 | 3.1556 |
| 08A three-model simplex | 2.7188 | 4.0545 | 0.9179 | 3.5216 | 6.5914 | 3.1202 |
| Affine calibration | 2.7727 | 4.1024 | 0.9159 | 3.4487 | 6.2129 | 3.1107 |
| Huber calibration | 2.7651 | 4.1116 | 0.9155 | 3.5233 | 6.4943 | 3.1442 |
| Predicted-age weights | 2.7436 | 4.0972 | 0.9161 | 3.5423 | 6.6232 | 3.1430 |
| Logistic gate | 2.7459 | 4.0957 | 0.9162 | 3.5565 | 6.6816 | 3.1512 |
| HGB two models | 2.8263 | 4.2411 | 0.9101 | 3.5887 | 6.5633 | 3.2075 |
| HGB three models | 2.8076 | 4.1974 | 0.9120 | 3.5781 | 6.5725 | 3.1928 |

Composite = 0.5 × MAE + 0.5 × macro age-bin MAE; it was not a new optimization target. The prior bases/scalar rules remain in the numerical bundle and aggregate proof, for **14 pipelines total**. All unfavorable HGB results remain visible. No post-score hyperparameter rescue was performed.

## All predeclared comparisons

| Candidate − reference | Role | MAE difference | Conditional 95% CI |
| :-- | :-- | --: | :-- |
| Logistic gate − Fixed 50/50 | primary | -0.0133 | [-0.0229, -0.0047] |
| Affine calibration − Fixed 50/50 | secondary | +0.0134 | [-0.0069, +0.0306] |
| Huber calibration − Fixed 50/50 | secondary | +0.0058 | [-0.0025, +0.0136] |
| Predicted-age weights − Fixed 50/50 | secondary | -0.0156 | [-0.0398, +0.0063] |
| HGB two models − Fixed 50/50 | secondary | +0.0670 | [+0.0112, +0.1250] |
| HGB three models − Fixed 50/50 | secondary | +0.0483 | [-0.0144, +0.1168] |
| Affine calibration − 08A three-model simplex | secondary | +0.0539 | [+0.0131, +0.0937] |
| Huber calibration − 08A three-model simplex | secondary | +0.0463 | [+0.0104, +0.0831] |
| Predicted-age weights − 08A three-model simplex | secondary | +0.0249 | [-0.0101, +0.0582] |
| Logistic gate − 08A three-model simplex | secondary | +0.0271 | [-0.0070, +0.0606] |
| HGB two models − 08A three-model simplex | secondary | +0.1075 | [+0.0490, +0.1679] |
| HGB three models − 08A three-model simplex | secondary | +0.0888 | [+0.0369, +0.1464] |
| HGB three models − HGB two models | secondary | -0.0187 | [-0.0693, +0.0314] |

Logistic gate versus fixed 50/50 was the single primary comparison, chosen before scoring. There are 12 secondary comparisons, none multiplicity-adjusted. In particular, the logistic gate is **+0.0271 years worse** than the existing simplex in point estimate, with an interval crossing zero. Neither HGB variant improves over fixed; two-model HGB has a conditional interval entirely above zero versus fixed.

All intervals use **1,000 paired draws over 1,708 near-duplicate candidate groups**, RNG 20260903, keeping fitted predictions/meta models fixed. They omit base/meta estimation, prior recipe/checkpoint selection and training-seed uncertainty. The favorable primary interval is conditional development evidence, not independent confirmation or proof of seed robustness. No tail/composite CI is claimed.

## Fold behavior

| Fold | Fixed | 08A simplex | Affine | Huber | Predicted-age weights | Logistic gate | HGB two | HGB three |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| 0 | 2.6851 | 2.5698 | 2.7217 | 2.6978 | 2.6379 | 2.6680 | 2.7603 | 2.6766 |
| 1 | 2.8842 | 2.8148 | 2.8763 | 2.8740 | 2.8758 | 2.8708 | 2.9321 | 2.8781 |
| 2 | 2.6596 | 2.5838 | 2.6878 | 2.6746 | 2.6268 | 2.6314 | 2.7274 | 2.6843 |
| 3 | 2.6311 | 2.7396 | 2.6520 | 2.6500 | 2.6489 | 2.6268 | 2.6889 | 2.8482 |
| 4 | 2.9349 | 2.8843 | 2.9245 | 2.9278 | 2.9272 | 2.9311 | 3.0216 | 2.9492 |

The logistic gate improves over fixed on **5/5 folds**; predicted-age weights improve on **4/5**. Two-model HGB worsens on **5/5**, and three-model HGB improves on only two folds. The gate improves over the simplex only on fold 3. These are descriptive fold comparisons, not independent seed replications.

## Age and source tradeoffs

| Age bin | Images | Fixed | 08A simplex | Affine | Logistic gate | HGB three |
| :-- | --: | --: | --: | --: | --: | --: |
| 0–10 | 145 | 0.8612 | 0.8414 | 0.8786 | 0.8200 | 0.8790 |
| 10–18 | 164 | 1.5111 | 1.4681 | 1.5476 | 1.4728 | 1.5488 |
| 18–30 | 794 | 2.0707 | 2.0022 | 2.1306 | 2.0455 | 1.9737 |
| 30–45 | 400 | 3.6433 | 3.6350 | 3.7098 | 3.6372 | 3.9220 |
| 45–60 | 166 | 4.8518 | 4.8541 | 4.7308 | 4.8860 | 5.2669 |
| 60+ | 58 | 8.3739 | 8.3288 | 7.6949 | 8.4773 | 7.8781 |

Affine calibration reduces 45+ macro MAE to **6.2129**, versus fixed **6.6129**, and 60+ MAE to **7.6949**, versus **8.3739**. Its fitted slopes are **1.0200–1.0331** with intercepts **−0.7612 to −0.3377**, expanding the prediction range slightly. Overall MAE worsens to 2.7727; this reduces older-age error at a cost to overall MAE.

The logistic gate lowers errors in the three younger bins but increases 45–60 and 60+ error versus fixed. Its 45+ macro MAE is **6.6816** and 60+ MAE **8.4773**. Three-model HGB lowers 60+ error but worsens the 30–45 and 45–60 bins. These observations do not select a subgroup-specific rule or additional tuning run.

| Source | Images | Fixed | 08A simplex | Predicted-age weights | Logistic gate | HGB three |
| :-- | --: | --: | --: | --: | --: | --: |
| fkg_ub | 383 | 2.5050 | 2.4351 | 2.4886 | 2.4870 | 2.5114 |
| iium | 1344 | 2.8317 | 2.7996 | 2.8163 | 2.8197 | 2.8920 |

These are mixed-site subgroup results, not cross-site transportability. All four disagreement quartiles are exported for every pipeline; quartile boundaries derive only from the two base predictions and never choose a routing rule.

## Execution, stored models and independent verification

The detached CPU process completed **16:31:41 → 16:32:16 UTC on 2026-12-10**, from clean Git **`4c944be`**. Thirty meta fits/predictions took approximately **5.13 seconds** in summed fit timers; end-to-end time includes W&B validation/upload/restore. No convergence warnings, other recorded fit warnings or single-class logistic fallbacks occurred. Both HGB variants completed all 250 iterations on every fold. There were zero new image training jobs or additional training seeds.

The versioned artifact `orieabyanm-brawijaya-university/orie-dental-age-estimation/stage08b-smart-v1:v0` contains **13 payloads**, including all **30 saved model/rule states**, train-only fit details, config/provenance, prediction/metric/split/quartile tables and report. All were downloaded and rehashed; the six parents add **66 verified payloads**, for **79 across seven bundles**. All seven cloud runs are `finished`.

Independent verification refit all 30 frozen rules with separate feature/constructor code on the other four folds, reconstructed predicted-age weights, checked train-only scaler statistics and replayed the downloaded states. All match the scientific predictions. These bounded CPU diagnostic refits did not change the experiment outputs, seed set or rankings. Independent NumPy metrics, 70 fold rows, 112 source/age rows, 56 disagreement rows and the grouped-difference bootstrap also match. Source hashes at the recorded clean Git commit, exact memberships and zero group overlap pass. All **149 pre-analysis tests** passed.

Local results: `runs/stage08b-smart-v1/`; downloaded artifact: `artifacts/restored/0n946w7h/`. `meta-models.joblib` restores all per-fold estimators, scalers and predicted-age rules; `meta-fit-details.json` records coefficients, iterations, bin searches and warnings. Patient-level predictions and fitted model binaries remain outside Git. No radiographs were loaded/uploaded, packages replaced or old notebooks/artifacts edited.

## Limits and next decision

This remains **development cross-fitting, not fully nested evaluation**. Although direct held labels are excluded from all meta-fitting/scaling, other folds’ base OOF features may come from models trained on the current held fold. Base checkpoints were validation-selected and recipes explored earlier. The previously opened historical holdout stays excluded.

Keep fixed 50/50 and the three-model simplex as existing references. Logistic gating gives a small conditional gain over fixed, while the simplex still has the lowest pooled MAE point estimate among these reported pipelines. This fixed-budget 08B study does not show that more flexible prediction-only stackers improve aggregate performance over the simpler three-model ensemble. Preserve the affine older-age tradeoff for later controlled investigation without turning it into a new selected recipe here.

08B is complete under the harmonized server protocol. The historical post-hoc best-model and absolute-score decision thresholds are not reused as confirmatory gates. The next methodological branch is 08C representation screening, to be specified separately; no resolution/view/image-model training or multi-seed run was launched by this stage.
