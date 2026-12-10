# Stage 08A fixed ensemble — completed

**The fixed 50/50 blend achieves OOF MAE 2.7593 years**, compared with DINOv3
2.8154 and ImageNet 3.0250 on the same 1,727 development images. The gain over
the primary DINOv3 reference is **0.0562 years**; the conditional 95% paired
group-bootstrap interval for blend − DINOv3 is **[−0.1117, +0.0035]**, crossing
zero. This is a small improvement in the point estimate, not strong evidence
of a robust improvement. The formula remains exactly 50/50.

**[W&B run vjd6d8t5](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/vjd6d8t5) · [Frozen protocol](../stage08a-fixed-protocol.md) · [Specification](../../configs/stage08a-fixed.yaml) · [Aggregate verification](stage08a-fixed-verification.json)**

![Fixed ensemble results and conditional comparisons](../assets/stage08a-fixed.svg)

## Deployable comparisons

Both bases come from the [matched low-LR five-fold family](2026-12-10-convnext-lr-fivefold.md),
with the same frozen folds and training seed 20260903. The blend receives only
their predictions: **0.5 × DINOv3 + 0.5 × ImageNet**, float64, no clipping or
rounding. No label is used to fit a coefficient, select a new weight or change
the per-image formula.

| Metric | DINOv3 | ImageNet | Fixed 50/50 |
| :-- | --: | --: | --: |
| **OOF MAE, years** | 2.8154 | 3.0250 | **2.7593** |
| RMSE, years | 4.2761 | 4.3365 | **4.1171** |
| R² | 0.9087 | 0.9061 | **0.9153** |
| Bias, prediction − target | −0.2627 | −0.0881 | −0.1754 |
| Macro age-bin MAE | 3.7107 | 3.7119 | **3.5520** |
| 45+ macro MAE | 7.0195 | **6.5670** | 6.6129 |
| Historical 30+ macro MAE | 5.9054 | 5.7095 | **5.6230** |
| Within ±1 year | 32.72% | 27.33% | **32.77%** |
| Within ±2 years | 53.33% | 49.68% | **53.79%** |
| Within ±5 years | **83.03%** | 80.78% | 82.80% |

The fixed blend improves MAE, RMSE and macro MAE point estimates over both
bases, but it does not dominate every metric. ImageNet retains lower 45+ macro
MAE, and DINOv3 has slightly higher within-five-year accuracy.

## Predeclared paired comparisons

| Comparison | MAE difference | Conditional 95% CI |
| :-- | --: | :-- |
| Fixed blend − DINOv3, primary | **−0.0562** | **[−0.1117, +0.0035]** |
| Fixed blend − ImageNet, secondary | −0.2658 | [−0.3238, −0.2150] |

The fixed primary reference was chosen in the preceding family, not after
seeing these blend results. The two planned comparisons use the same 1,000
resampling draws over 1,708 near-duplicate candidate groups, with analysis RNG
20260903. Negative differences favor the blend. These are conditional
development intervals; they omit base-model training, checkpoint/model/recipe
selection and seed uncertainty. No tail macro-MAE CI is claimed.

The observed gain is about **2.0%** of DINOv3's MAE. It is smaller than the old
notebook's descriptive 0.10-year gain threshold, and the primary interval
crosses zero. The result supports keeping 50/50 as a simple reference; it does
not justify calling the improvement established or changing the weights here.

## Fold and subgroup behavior

| Fold | DINOv3 MAE | ImageNet MAE | Fixed blend MAE | Blend − DINOv3 |
| :-- | --: | --: | --: | --: |
| 0 | 2.5871 | 3.0140 | 2.6851 | +0.0980 |
| 1 | 3.0052 | 3.1469 | 2.8842 | −0.1210 |
| 2 | 2.7416 | 2.9616 | 2.6596 | −0.0820 |
| 3 | 2.7273 | 2.8929 | 2.6311 | −0.0962 |
| 4 | 3.0141 | 3.1086 | 2.9349 | −0.0791 |

The blend has lower MAE than DINOv3 in **four of five folds** and is worse on
fold 0. All folds are retained. On the two source subgroups, blend MAE is
**2.5050** for FKG UB (383 images) and **2.8317** for IIUM (1,344 images),
versus DINOv3 2.5336 and 2.8958. These are mixed-site development subgroups,
not cross-site transfer estimates.

At ages 45–60, blend MAE is **4.8518**, lower than both endpoints. At 60+,
blend MAE is **8.3739**, between DINOv3 8.9645 and ImageNet 8.0038. Subgroup
comparisons remain descriptive and were not used to select routing rules.

## Error complementarity and oracle diagnostic

| Base-pair diagnostic | Value |
| :-- | --: |
| Residual Pearson correlation | 0.8286 |
| Residual Spearman correlation | 0.7463 |
| Absolute-error Pearson correlation | 0.7634 |
| DINOv3 strictly lower per-image error | 55.94% |
| ImageNet strictly lower per-image error | 44.01% |
| Exact per-image error tie | 0.06% |
| Opposite residual signs | 24.15% |
| Blend beats both endpoint predictions | 12.22% |
| Mean absolute prediction disagreement | 1.8582 years |
| 90th percentile disagreement | 4.0597 years |

High base-error correlations leave limited benefit for a fixed average.
Most of the observed gain is concentrated in the highest-disagreement quartile:

| Disagreement group | Images | Mean disagreement | DINOv3 MAE | Fixed MAE | Fixed − DINOv3 |
| :-- | --: | --: | --: | --: | --: |
| Q1, lowest | 432 | 0.3081 | 2.0166 | 2.0125 | −0.0041 |
| Q2 | 432 | 1.0327 | 2.5014 | 2.5182 | +0.0168 |
| Q3 | 431 | 1.9380 | 2.6234 | 2.6285 | +0.0050 |
| Q4, highest | 432 | 4.1540 | 4.1198 | 3.8776 | −0.2422 |

The **label-informed hard-selection oracle** has MAE **2.1521**, choosing the
lower-error endpoint for each image using its true age. That is a diagnostic,
not a deployable result. It is 0.6071 years below the fixed blend here, but this
does not show that a learned gate can identify those choices. The oracle only
bounds hard selection between the two endpoint predictions; averaging opposing
errors can beat that oracle in other data. Oracle predictions never enter the
deployable table, exported prediction columns, or a selection rule.

## Execution and verification

The CPU-only study ran **11:08:23 → 11:08:42 UTC on 2026-12-10**, from clean
Git **`918cb35`**. It fit **zero** image or meta-model parameters and launched
no GPU training. The W&B artifact
`stage08a-fixed-convnext-v1:v0` was downloaded and all **14 payload checksums**
verified. Both parent OOF bundles were also rehashed: **16 input payloads**.
All three corresponding cloud runs are `finished`.

Independent verification checked exact frozen ID/label/group/fold alignment,
an independent NumPy mean of both base arrays, NumPy MAE/RMSE, all fold/subgroup/
quartile tables, the nondeployable oracle separation, and a separate grouped
MAE-difference bootstrap implementation. All match the saved outputs. Source
digests match the clean analysis commit. The full pre-analysis test suite
passed **98 tests**. Old model/OOF artifacts, training code and historical
notebooks were preserved.

Outputs live under `runs/stage08a-fixed-convnext-v1/`: numeric predictions,
metrics, paired bootstrap, subgroup/fold/disagreement tables, correlations,
oracle diagnostic, provenance, checksums and completion record. The downloaded
bundle is in `artifacts/restored/vjd6d8t5/`. Git contains only aggregate
evidence, report, plot and source/config. No radiographs were loaded/uploaded;
the historical holdout was excluded from scoring.

## Scope and next decision

This completes the **fixed-blend/complementarity branch of 08A** under the
harmonized server protocol. It is not an exact historical-score replay or a
complete rerun of the old notebook's learned two/three-model weight searches.
Those are separate future comparisons. Current base recipes differ from the
historical Kaggle runs, and earlier development exploration informed them.
Fixed, label-free coefficients do not turn validation-selected OOF inputs into
an independent test or establish training-seed robustness.

The fixed blend remains a useful baseline. A separately frozen cross-fitted
weight or stacking comparison can test whether limited complementarity can be
used more effectively; oracle headroom alone is insufficient justification for
a heavy gate or new image-model training. No such search, learned model,
additional seed or later stage was launched in this fixed analysis.

**Subsequent comparison:** the separately frozen [two-model scalar cross-fitting
branch](2026-12-10-stage08a-crossfit.md) completed at 11:46:53 UTC. Its small
additional MAE gains have conditional intervals crossing zero and worsen
macro/tail errors relative to the fixed blend. The fixed reference and all
original artifacts above remain unchanged.
