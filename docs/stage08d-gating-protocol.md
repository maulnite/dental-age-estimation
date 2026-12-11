# Stage 08D — grouped expert-gating screening

Orie authorized implementation and execution on **2026-12-11** after the
completed 08C representation study. Family `stage08d-expert-gating-v1`;
[specification](../configs/stage08d-gating.yaml). Commit this protocol, all
search grids, source hashes, input identities and meta assignment before
scientific fitting. Preserve completed inputs and all unfavorable outcomes.

## Population and saved experts

Use exactly the **345 validation rows of development fold 0**, from the
existing 1,727-image development manifest. Both experts are saved 08C inputs:

- Stretch-256: stable low-LR ConvNeXt-Tiny DINOv3, run `9b44322d`.
- Dual-view-320: shared-backbone panorama/local/difference model, run `bb346444`.

Both use training seed **20260903**, the same 1,382 training images and
345 validation images, maximum 20 epochs and best-validation-MAE selection.
08C's pinned summary `yo4nlvx4` and all four representation model bundles are
validated against their original saved predictions, metrics, configs and
restored checksums: **48 parent payloads**. No radiographs are opened, uploaded
or added to Git. No new image model, extra seed or holdout evaluation occurs.

This stage asks whether age-dependent mixing adds value to these experts.
Historical claims that the dual view specializes in older ages are hypotheses;
they are not assumed to hold for the harmonized server recipe.

## Grouped meta folds

Make **five meta folds within these 345 rows**, using scikit-learn's
`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260903)`.
Stratification is `source + age_bin`; near-duplicate candidate `group_id`
remains indivisible. All 341 groups receive exactly one meta fold. Original
image-level `cv_fold=0` is unchanged. Freeze the ordered assignment digest in
the specification; keep sample-level assignments only in ignored run outputs.

For each meta fold fit rules on the other four meta folds, then apply them to
the held rows. All methods use the same assignment. Label strata are used to
balance the split, but no held true age enters its gate's parameter fit.
Rule inference receives only the two expert predictions; its sole age feature
is their arithmetic mean. Institution, IDs and true age are not gate features.

## Methods and fixed budgets

Every rule predicts `(1-w) * stretch + w * dual`. Weights are bounded [0,1];
there is no prediction clipping or calibration. Keep all seven methods:

| Method | Frozen rule or search |
| :-- | :-- |
| Stretch | Original saved prediction |
| Dual-view | Original saved prediction |
| Fixed 50/50 | Arithmetic mean, no fitting |
| CF global weight | 101 ascending weights 0.00–1.00, step .01 |
| CF predicted-age bins | Predicted-mean boundaries 18/30/45/60; learn a weight in each training bin on the same 101 grid; fewer than 10 rows falls back to training global weight; shrink with `n/(n+60)` toward training global weight |
| CF sigmoid gate | `w = maximum / (1 + exp(-clip((predicted_mean-threshold)/temperature, -30, 30)))`; thresholds 30–60 inclusive, step 1; temperatures 2/3/4/5/7.5/10/15/20; maximum .50/.75/1.00; **744 candidates** |
| CF linear gate | `w = clip(intercept + slope*predicted_mean, 0, 1)`; intercepts −1.5 to .5 at step .1; slopes 0 to .06 at step .005; **273 candidates** |

Minimize pooled **meta-training MAE** for every search. Resolve exact ties by
the first candidate in declared ascending order (sigmoid: threshold, then
temperature, then maximum; linear: intercept, then slope). Linear grids use
integer-derived decimals to avoid incidental `arange` endpoint drift. No
post-results grid changes, per-site search, full-data refit or method selection.
There are **20 saved meta rules**: four fitted methods × five meta folds.

Also report a **diagnostic hard endpoint oracle** selecting the expert with
smaller true-label error, ties favoring stretch. It is nondeployable and is
excluded from method selection and comparisons. It bounds hard selection
between those two endpoints only, not arbitrary blends.

## Primary question and reporting

**Primary comparison: CF sigmoid gate minus CF global weight in overall MAE.**
The learned constant control tests whether an age-dependent rule improves
beyond simply learning an overall preference for one expert. The sigmoid
family and this comparison are chosen before fitting, not from the leaderboard.

Freeze **15 comparisons**: each of age-bin/sigmoid/linear versus CF global,
fixed 50/50, stretch and dual (12); CF global versus fixed 50/50, stretch and
dual (3). The other 14 are secondary and unadjusted. Compare all methods on
the same rows; no winner-only report or historical absolute-success threshold.

Report MAE, RMSE, R², bias, prediction spread, within-1/2/5 accuracy, macro
age-bin MAE, explicit 45+ and historical 30+ macro MAE and descriptive equal
MAE/macro composite. Preserve per-meta-fold, age-bin, source and predicted-age
weight behavior, all search curves, split digests and parameters.

Use **1,000 paired near-duplicate-group bootstrap draws**, analysis seed
20260903, fixed fitted predictions. These are conditional screening intervals;
they omit image/gate fitting, checkpoint/configuration selection, seed and
multiple-comparison uncertainty. Meta folds are not additional image-training
folds or seed replicas. The experts' checkpoints were selected using this
same 345-row fold. Gate cross-fitting removes direct held-label parameter
fitting but does not undo that earlier selection or create an unseen test.

## Execution, verification and scope boundary

CPU only, four threads, process-local CUDA exclusion. W&B starts before
scientific fitting in the existing authorized workspace. Save resolved spec,
clean Git revision, environment, source/manifest/assignment hashes, numeric
predictions, all 20 JSON rules, search details, tables and checksums. Upload a
numeric artifact and download it again for checksum verification.

An independent verifier enumerates candidates through scalar loops, checks
all selections/curves, replays the downloaded rules, recomputes metrics and
all 15 intervals, and verifies original/restored parent bytes and cloud run
completion. Tests include held-label perturbation with the assignment held
fixed, exact tie handling, group leakage rejection, sparse-bin fallback and
JSON-rule replay. Synthetic test fits do not use real scientific labels.

```bash
.venv/bin/python scripts/run_expert_gating.py --validate-inputs
.venv/bin/python scripts/run_expert_gating.py
.venv/bin/python scripts/verify_expert_gating.py
```

The historical 08D used 291 cases and two-seed-averaged 08C experts. This
harmonized family uses verified fold-0 membership and one training seed;
grouped meta folds and the learned global-weight control are explicit changes.
The historical notebook remains byte-for-byte preserved locally.

08E is a later separately frozen family. The proposed matched continuation
reuses the two 320-resolution fold-0 models and trains folds 1–4 for **both**
single-view and dual-view, eight new jobs, while reusing existing stretch OOF.
This 08D runner never starts that GPU work, later fusion, specialists or
multi-seed robustness automatically.

**Execution outcome:** this frozen family completed on 2026-12-11 from
clean source `89911e5`. All 20 rules and 62 new/parent payloads independently
verify; the primary interval crosses zero. See the
[complete results and limits](results/2026-12-11-stage08d-gating.md).
