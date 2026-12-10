# Stage 08B — cross-fitted calibration, stacking and predicted-age gating

Authorized by Orie on **2026-12-10**, following the completed three-model 08A
branch. Family `stage08b-smart-v1`; [frozen configuration](../configs/stage08b-smart.yaml).
Commit/push this protocol and pinned sources before fitting actual OOF data.

**Completed 2026-12-10 at 16:32:16 UTC**, frozen source `4c944be`: logistic gate
MAE 2.7459 vs fixed 2.7593, primary conditional CI [−0.0229, −0.0047]. No new
method beats the prior simplex MAE 2.7188. All 30 states replay and independent
refits match; 13 new + 66 parent payloads verified. See the
[full result](results/2026-12-10-stage08b-smart.md).

## Inputs and comparison boundary

Reuse the exact three base OOF arrays, frozen 1,727-image development cohort,
five grouped folds and base training seed **20260903**. Preserve eight prior
pipelines: three bases, fixed 50/50, two prior scalar objectives, matched
step-0.05 pair and three-model simplex. Rehash all **66 payloads in six parent
bundles**, verify memberships/labels/groups/folds, configurations, environment,
original EfficientNet fold lineage and recomputed base/control metrics.

The intervention is the meta-level calibration/fusion rule. No image training,
new data, image preprocessing, split, checkpoint or additional seed changes.
EfficientNet's native-head/common-LR recipe differs from the standardized-head/
low-LR ConvNeXt recipe, as documented in 08A. Historical holdout remains excluded.

## Six fixed methods, no tuning sweep

For held folds 0–4, use only the other four folds for every fitting step.

| Method | Frozen fitting rule |
| :-- | :-- |
| Affine calibration | `LinearRegression`, intercept + slope on fixed pair mean |
| Huber calibration | Same input; epsilon 1.35, alpha 1e-4, max_iter 1000 |
| Predicted-age weights | Pair weight grid 0–1, 101 points; six bins of predicted pair mean; minimum bin count 40; shrink n/(n+100) toward learned meta-training global weight |
| Logistic winner gate | Training label = DINOv3 has strictly smaller absolute error; train-only StandardScaler then L2 logistic regression C=1, max_iter 2000 |
| Two-model HGB stacker | Absolute-error loss, LR .04, 250 iterations, 15 leaves, min leaf 30, L2=2 |
| Three-model HGB stacker | Same HGB settings, adding EfficientNet prediction |

All estimator defaults are expanded and pinned in the YAML, including package
versions for SciPy/joblib/threadpoolctl. No per-fold hyperparameter choice,
clipping, rounding, full-OOF refit, best-method selection or extra objective.
Fail on a convergence warning; preserve failed evidence rather than silently
dropping a method. If the logistic training labels contain one class, return
that constant class probability and record the fallback explicitly.

Deployable feature order: DINOv3 prediction, ImageNet prediction, their mean,
signed difference and absolute disagreement. The secondary three-model HGB
adds only EfficientNet prediction. Target age, true age-bin, site, ID, group
and fold are never features. Affine/Huber use only the prediction mean.

Predicted-age bins have boundaries 10/18/30/45/60, left-closed, with open outer
ends. Route by **predicted mean**, not true age. Search raw bin weights on
meta-training labels only, choosing the first exact minimum in ascending
DINOv3 weight. With fewer than 40 rows, use the learned global weight; empty
bins also fall back. Shrink toward that learned global weight, following the
notebook code rather than its imprecise prose reference to 0.5.

Logistic training ties choose ImageNet (class 0); inference uses the DINOv3
win probability as a soft mixture weight, not a hard winner switch. Scaler
statistics come exclusively from meta-training features. Predicted-age and
logistic mixtures stay between the endpoint predictions; calibrators/HGB
can output outside that interval and are never clipped after evaluation.

## Deliberate historical deviations

Use **20260903** for every stochastic estimator in every fold, including both
HGB variants. Historical HGB used seed+fold and seed+100+fold; the shared server
single-seed policy supersedes those offsets. Disable HGB internal early stopping
explicitly and use the full 250-iteration budget with no internal validation
split. Preserve all original notebooks and prior artifacts unchanged.

Replace historical post-hoc “best smart model” inference with a predeclared
primary **logistic gate − fixed 50/50 OOF MAE**. This primary tests a learned
soft gate on the same two base predictions. Predeclare all six methods versus
fixed and versus the existing three-model simplex, plus three-model HGB versus
two-model HGB: **13 comparisons**, one primary and 12 secondary. All are
reported without multiplicity correction; no primary replacement after scoring.

## Evaluation, artifacts and limits

Report all 14 pipelines' pooled/per-fold MAE, RMSE, R², bias, macro age-bin MAE,
within-1/2/5-year accuracy, explicit 45+ and historical 30+ macro MAE, equal
MAE/macro composite, source and age subgroups, and disagreement quartiles.
Quartiles use only the two base predictions, keep ties together and are
descriptive; no subgroup metric chooses a new route or recipe.

Use **1,000 paired near-duplicate-group bootstrap draws**, RNG **20260903**,
pooled MAE differences, keeping fitted predictions fixed. Intervals exclude
base/meta-model estimation, prior recipe/checkpoint selection and training-seed
uncertainty. No composite/tail CI, independent confirmation or multi-seed
robustness follows from them.

This is **development cross-fitting, not fully nested evaluation**. The other
folds' OOF base features may depend on models trained on the current held fold;
checkpoints were validation-selected and recipes screened earlier. Meta-fit
excludes direct held labels, but those dependencies remain. The historical
holdout was already opened in Notebook 06 and is excluded.

Fit exactly **30 meta rules** (six methods × five folds), on CPU with four
threads and process-local GPU exclusion. Start W&B before validation/fitting;
link all six inputs. Save the 30 model/rule states in `meta-models.joblib`,
train-only fit details including coefficients/scalers/age-bin searches and
warnings, split audits, all prediction/metric tables, config, clean Git commit,
environment and source/data/checksum records. Replay serialized states before
upload, then download and hash-check the cloud bundle before marking complete.
Patient-level exports/checkpoints stay out of Git. No package replacements.

Independent verification refits each frozen estimator on the other four folds
using separate feature/constructor code, reconstructs predicted-age weights,
replays downloaded states, independently recomputes tables/quartiles and grouped
bootstrap, and checks provenance/source/cloud identities. These bounded CPU
verification refits are diagnostic checks, not extra experimental seeds or
backbone training. Tests enforce fitting membership, feature boundaries,
train-only scaler statistics, sparse-bin fallback, gate ties, serialization,
source guards and complete fold coverage.

```bash
.venv/bin/python scripts/run_smart_stacking.py --validate-inputs
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m pytest -q
# Commit/push before fitting actual OOF inputs.
.venv/bin/python scripts/run_smart_stacking.py
.venv/bin/python scripts/verify_smart_stacking.py
```

08C representation screening, image-level experts/dual views and later
multi-seed robustness are separate future families. This run does not start them.
