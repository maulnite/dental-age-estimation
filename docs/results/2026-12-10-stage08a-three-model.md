# Stage 08A three-model simplex ensemble — completed

**Adding EfficientNet gives OOF MAE 2.7188 years**, compared with the matched two-model step-0.05 control **2.7475** and fixed 50/50 **2.7593**. The predeclared primary difference is **−0.0288 years**, conditional group-bootstrap 95% CI **[−0.0604, +0.0041]**, crossing zero. The incremental benefit over the matched pair remains uncertain.

The secondary comparison against fixed 50/50 is **−0.0405 years**, CI **[−0.0757, −0.0041]**. This interval excludes zero conditional on the fitted predictions, but is unadjusted for multiple comparisons and excludes earlier recipe/model/weight selection uncertainty. It does not override the primary result or establish independent confirmation.

**[W&B empfpc2h](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/empfpc2h) · [Frozen protocol](../stage08a-three-model-protocol.md) · [Specification](../../configs/stage08a-three-model.yaml) · [Aggregate verification](stage08a-three-model-verification.json)**

![Three-model simplex ensemble results](../assets/stage08a-three-model.svg)

## Fixed population and pipeline comparison

The new rule combines the existing matched low-LR ConvNeXt-Tiny DINOv3 and ImageNet arrays with the original EfficientNet-B0 baseline. All **1,727 development images**, five historically verified grouped folds and base training seed **20260903** are unchanged. No image model is retrained. Prior fixed and two-model CF outputs are reused without refitting.

EfficientNet keeps its native head/raw-age target and LR 2e-4. The ConvNeXt pair keeps standardized head/target with backbone LR 3e-5 and head LR 2e-4. This comparison tests adding an existing prediction pipeline; architecture, pretraining and training recipe are not separated causally.

For each held fold, choose nonnegative weights summing to one using **only the other four folds**. The grid has 231 integer-coordinate triples at step 0.05. Selection minimizes meta-training pooled MAE with a frozen exact-minimum tie rule. The matched two-model control restricts the same grid to EfficientNet weight zero, leaving 21 candidates. This controls grid resolution, which differs from the prior 101-candidate step-0.01 pair.

## Complete comparison

| Method | OOF MAE | RMSE | R² | Macro MAE | 45+ macro MAE | Composite |
| :-- | --: | --: | --: | --: | --: | --: |
| DINOv3 | 2.8154 | 4.2761 | 0.9087 | 3.7107 | 7.0195 | 3.2631 |
| ImageNet | 3.0250 | 4.3365 | 0.9061 | 3.7119 | 6.5670 | 3.3685 |
| EfficientNet | 3.0336 | 4.3955 | 0.9035 | 3.7688 | 6.6815 | 3.4012 |
| Fixed 50/50 | 2.7593 | 4.1171 | 0.9153 | 3.5520 | 6.6129 | 3.1556 |
| Prior CF-MAE, step .01 | 2.7478 | 4.1300 | 0.9148 | 3.5712 | 6.7154 | 3.1595 |
| Prior CF-Composite | 2.7516 | 4.1225 | 0.9151 | 3.5613 | 6.6669 | 3.1564 |
| Matched two-model MAE, step .05 | 2.7475 | 4.1288 | 0.9148 | 3.5678 | 6.7043 | 3.1577 |
| Three-model MAE, step .05 | 2.7188 | 4.0545 | 0.9179 | 3.5216 | 6.5914 | 3.1202 |

The three-model rule has the lowest pooled MAE, RMSE, macro MAE and composite point estimates among these eight reported pipelines. ImageNet alone retains lower 45+ macro MAE. Composite is the equal average of overall MAE and macro age-bin MAE; it is reported descriptively and was not an additional fitting objective.

## Predeclared comparisons

| Three-model rule − reference | Role | MAE difference | Conditional 95% CI |
| :-- | :-- | --: | :-- |
| Matched two-model MAE, step .05 | primary | -0.0288 | [-0.0604, +0.0041] |
| Fixed 50/50 | secondary | -0.0405 | [-0.0757, -0.0041] |
| Prior CF-MAE, step .01 | secondary | -0.0290 | [-0.0607, +0.0033] |
| DINOv3 | secondary | -0.0967 | [-0.1449, -0.0417] |

The point-estimate improvement is approximately **1.05%** over the matched pair and **1.47%** over fixed 50/50. Both the primary matched-pair interval and the secondary prior-CF-MAE interval cross zero. Four comparisons were frozen before fitting; all are reported, with no post-hoc reference replacement or multiplicity adjustment.

Intervals use **1,000 paired draws over 1,708 near-duplicate candidate groups**, analysis RNG 20260903. They keep chosen weights and predictions fixed; they omit model/weight estimation, checkpoint/recipe selection and training-seed uncertainty. No composite/tail CI, fully nested estimate or independent test claim follows from these intervals.

## Selected coefficients and fold stability

| Held fold | DINOv3 fraction | ImageNet fraction | EfficientNet fraction | Matched two-model MAE | Three-model MAE | Difference |
| :-- | --: | --: | --: | --: | --: | --: |
| 0 | 0.50 | 0.30 | 0.20 | 2.6488 | 2.5698 | -0.0790 |
| 1 | 0.55 | 0.25 | 0.20 | 2.8793 | 2.8148 | -0.0646 |
| 2 | 0.55 | 0.20 | 0.25 | 2.6417 | 2.5838 | -0.0579 |
| 3 | 0.45 | 0.20 | 0.35 | 2.6285 | 2.7396 | +0.1110 |
| 4 | 0.55 | 0.20 | 0.25 | 2.9379 | 2.8843 | -0.0536 |

EfficientNet receives **20–35%** weight across the five meta-training fits. All ten new searches (five unrestricted and five matched-boundary) have unique exact minima. Each fold uses its own coefficients; no mean coefficient, full-OOF refit or deployment rule is chosen after evaluation.

The three-model rule lowers MAE in **four of five folds** versus the matched pair, fixed blend and prior CF-MAE. Fold 3 is worse: **2.7396** versus matched pair **2.6285** and fixed **2.6311**. It receives the largest EfficientNet fraction, **35%**, selected on the other folds; EfficientNet itself has MAE **3.5390** on this held fold. This illustrates limited transfer of fitted weights across folds. The unfavorable fold is retained without retuning.

## Descriptive complementarity

| Pair | Residual Pearson correlation | Absolute-error Pearson correlation |
| :-- | --: | --: |
| DINOv3 / ImageNet | 0.8286 | 0.7634 |
| DINOv3 / EfficientNet | 0.7511 | 0.6524 |
| ImageNet / EfficientNet | 0.7722 | 0.6777 |

EfficientNet has lower residual correlation with each ConvNeXt than the ConvNeXt pair has with each other. This is descriptive evidence of differing errors; a lower correlation or a nonzero chosen weight alone does not establish a robust benefit. Architecture and base training recipes both differ.

## Age and source behavior

| Age bin | Images | Fixed MAE | Prior CF-MAE | Matched pair MAE | Three-model MAE |
| :-- | --: | --: | --: | --: | --: |
| 0–10 | 145 | 0.8612 | 0.8160 | 0.8163 | 0.8414 |
| 10–18 | 164 | 1.5111 | 1.5185 | 1.5177 | 1.4681 |
| 18–30 | 794 | 2.0707 | 2.0443 | 2.0452 | 2.0022 |
| 30–45 | 400 | 3.6433 | 3.6175 | 3.6191 | 3.6350 |
| 45–60 | 166 | 4.8518 | 4.8975 | 4.8932 | 4.8541 |
| 60+ | 58 | 8.3739 | 8.5332 | 8.5153 | 8.3288 |

The 45+ macro point estimate improves slightly over fixed (6.5914 vs 6.6129), but 45–60 MAE is slightly worse (4.8541 vs 4.8518). At 60+, error remains high (**8.3288 years**, 58 images). Relative to the matched pair, 0–10 and 30–45 are slightly worse while the other four bins improve. These descriptive tradeoffs do not select a routing rule.

| Source | Images | Fixed MAE | Matched pair MAE | Three-model MAE |
| :-- | --: | --: | --: | --: |
| fkg_ub | 383 | 2.5050 | 2.4829 | 2.4351 |
| iium | 1344 | 2.8317 | 2.8230 | 2.7996 |

These are mixed-site development subgroup estimates, not cross-site transportability results.

## Execution and independent verification

The CPU-only run completed **13:29:42 → 13:30:06 UTC on 2026-12-10**, from clean Git **`8e5d6ad`**. It executed ten deterministic meta-rule fits, zero new image training jobs and no additional training seeds. Four CPU threads and process-local GPU exclusion were used, with no dependency replacement.

W&B artifact `orieabyanm-brawijaya-university/orie-dental-age-estimation/stage08a-three-model-v1:v0` contains **14 payload files**, all downloaded and SHA-256 verified. The five restored parent bundles contain **52 payloads**; all were rehashed, for **66 verified payloads across six bundles**. All six cloud runs are `finished`. EfficientNet's five original fold config/provenance/prediction sets were separately checked against its immutable OOF lineage.

Independent verification enumerates the integer simplex through an alternative triple loop, computes each candidate with scalar arithmetic, reconstructs all 1,155 score rows, ten selections, eight prediction vectors, 40 fold rows and 64 subgroup rows. All metric tables, base correlations and a separate group-difference bootstrap match. Exact cohort/split/group memberships, clean Git source hashes and artifact checksums pass. All **129 pre-analysis tests** passed, including held-label perturbation isolation and a synthetic useful third model.

Local outputs: `runs/stage08a-three-model-v1/`. Coefficients, candidate curves, split audits, numerical predictions/metrics/correlations, config, provenance and checksums remain there. Downloaded bundle: `artifacts/restored/empfpc2h/`. Git stores aggregate evidence and figures only. No radiographs were loaded/uploaded; original notebooks and old sources/artifacts remain unchanged.

## Interpretation and next scope

The three-model rule is a useful development candidate with broader point-estimate gains than the preceding scalar pair search. Its incremental improvement over the matched pair remains uncertain, and the fold-3 deterioration deserves attention. Fixed 50/50 remains the simple reference; retain both learned pair and three-model results as comparisons rather than selecting a winner from this table.

This completes the planned deployable ensemble branches of 08A under the harmonized server protocol: fixed/complementarity, two-model MAE/composite weights and the secondary three-model simplex. It is not an exact historical-score reproduction. The old full-OOF optimistic search and post-hoc winner selection are omitted.

Cross-fitting excludes direct held labels from coefficient fitting, but the other folds’ base predictions may depend on models trained on the current held fold. Each base checkpoint is validation-selected, and recipes were screened earlier. This is development analysis, not fully nested independent confirmation or seed robustness. The historical holdout was already opened and stays excluded.

The next methodological branch is 08B calibration/stacking/gating on the frozen OOF inputs, with separately frozen methods, references and seed controls. No 08B fitting or later image-model training was launched in this run.

**Subsequent comparison:** [08B](2026-12-10-stage08b-smart.md) completed at
16:32:16 UTC. Its logistic gate reaches MAE 2.7459, with a small conditional
gain over fixed 50/50; none of the six new methods beats this simplex's MAE
2.7188. The original simplex artifacts and coefficients remain unchanged.
