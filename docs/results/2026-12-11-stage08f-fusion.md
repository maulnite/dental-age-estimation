# Stage 08F · cross-fitted global/dual fusion

**Completed and independently verified, 2026-12-11 at 18:06:00 UTC.** Four predeclared methods / 20 meta-rule fits use the existing **1,727 development images / 1,708 near-duplicate groups**, five frozen folds and seed **20260903**. Execution including tracking, artifact restoration and verification took **35.75 seconds**; fitting/prediction itself took **0.97 seconds**. No image model was retrained.

**Finding:** the primary logistic gate gives MAE **2.6788** versus fixed 50/50 **2.6805**, a **−0.0017-year** change whose conditional grouped interval **[−0.0072, +0.0021] crosses zero**. Piecewise routing has the lowest point estimate, **2.6703**, but its interval versus fixed mixing also crosses zero. None of the four methods establishes an improvement over fixed 50/50 under this conditional comparison.

[Frozen protocol](../stage08f-fusion-protocol.md) · [Specification](../../configs/stage08f-fusion.yaml) · [Independent proof](stage08f-fusion-verification.json) · [W&B 9sr9nfbm](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/9sr9nfbm)

![All fusion methods and conditional intervals](../assets/dual-fusion.svg)

## All predeclared controls and methods

Each held-fold rule is fitted only on the other four folds. Features come only from global and dual prediction vectors; target age and institution do not enter inference. The inherited base-OOF dependencies remain, as discussed below.

| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: |
| Global ConvNeXt | 2.7593 | 4.1171 | 3.5520 | 6.6129 |
| Dual-view | 2.7528 | 4.0429 | 3.4911 | 6.5093 |
| Fixed global+dual 50/50 | 2.6805 | 3.9696 | 3.4501 | 6.4879 |
| Historical fixed sigmoid | 2.7602 | 4.1056 | 3.4972 | 6.4513 |
| CF constant weight | 2.6836 | 3.9675 | 3.4509 | 6.4908 |
| CF piecewise gate | 2.6703 | 3.9688 | 3.4262 | 6.4200 |
| CF capped sigmoid | 2.6792 | 3.9711 | 3.4279 | 6.4146 |
| CF logistic gate | 2.6788 | 3.9594 | 3.4551 | 6.5186 |

Piecewise routing lowers the MAE point estimate by **0.0102 years**, around **3.7 days**, while logistic routing lowers it by around **0.6 days**. Logistic has the lowest RMSE in this table but slightly worse age-bin macro and 45+ tail MAE than fixed mixing. Piecewise and capped sigmoid trade different subgroup metrics; there is no universal metric winner.

## All 11 predeclared paired comparisons

Negative differences favor the candidate. The bootstrap conditions on fitted predictions, resampling the same 1,708 near-duplicate groups 1,000 times with seed 20260903. Only logistic minus fixed is primary; secondary intervals are unadjusted.

| Candidate − reference | Δ MAE | Conditional 95% CI | Role |
| :-- | --: | :-- | :-- |
| CF constant weight − Fixed global+dual 50/50 | +0.003108 | [-0.000802, +0.007162] | secondary |
| CF piecewise gate − Fixed global+dual 50/50 | -0.010195 | [-0.023351, +0.003414] | secondary |
| CF capped sigmoid − Fixed global+dual 50/50 | -0.001321 | [-0.009843, +0.006931] | secondary |
| CF logistic gate − Fixed global+dual 50/50 | -0.001693 | [-0.007228, +0.002062] | primary |
| CF piecewise gate − CF constant weight | -0.013303 | [-0.026774, -0.000049] | secondary |
| CF capped sigmoid − CF constant weight | -0.004429 | [-0.014689, +0.005855] | secondary |
| CF logistic gate − CF constant weight | -0.004802 | [-0.009387, -0.000684] | secondary |
| CF constant weight − Global ConvNeXt | -0.075621 | [-0.118465, -0.031221] | secondary |
| CF piecewise gate − Global ConvNeXt | -0.088924 | [-0.128466, -0.043937] | secondary |
| CF capped sigmoid − Global ConvNeXt | -0.080050 | [-0.120441, -0.037298] | secondary |
| CF logistic gate − Global ConvNeXt | -0.080422 | [-0.123475, -0.036790] | secondary |

All four intervals versus fixed 50/50 cross zero. Piecewise and logistic beat the learned constant control under secondary conditional intervals, but that constant control is slightly worse than fixed 50/50. These secondary comparisons therefore do not establish superiority over the practical fixed reference. The piecewise-versus-constant upper endpoint is only approximately −0.000049 years; retain its exact value and multiplicity caveat.

## Fold and institution checks

| Fold | Fixed 50/50 | CF constant | CF piecewise | CF capped sigmoid | CF logistic |
| --: | --: | --: | --: | --: | --: |
| 0 | 2.5337 | 2.5367 | 2.5548 | 2.5298 | 2.5389 |
| 1 | 2.7865 | 2.7862 | 2.7524 | 2.8054 | 2.7868 |
| 2 | 2.6286 | 2.6394 | 2.6313 | 2.6170 | 2.6166 |
| 3 | 2.6157 | 2.6181 | 2.6009 | 2.6015 | 2.6159 |
| 4 | 2.8371 | 2.8369 | 2.8116 | 2.8411 | 2.8348 |

| Institution | n | Fixed 50/50 | CF piecewise | CF logistic |
| :-- | --: | --: | --: | --: |
| FKG UB | 383 | 2.4138 | 2.3928 | 2.4131 |
| IIUM | 1344 | 2.7565 | 2.7494 | 2.7546 |

These are mixed-site development subgroup checks, not independent cross-site transportability estimates. Full fold, site, age-bin, disagreement-quartile and predicted-age weight tables are retained in the private numeric artifact.

## Learned routing behavior

Constant dual weights are close to one half. Piecewise gates use a predicted-age proxy and shrink sparse-bin estimates toward the training-only global weight; no true-age bins are used at inference.

| Held fold | Constant dual weight | Sigmoid threshold | Temperature | Lower / upper dual cap |
| --: | --: | --: | --: | :-- |
| 0 | 0.480 | 60 | 2 | 0.45 / 1 |
| 1 | 0.513 | 58 | 2 | 0.45 / 1 |
| 2 | 0.581 | 60 | 2 | 0.45 / 1 |
| 3 | 0.549 | 60 | 2 | 0.45 / 0.8 |
| 4 | 0.505 | 58 | 2 | 0.45 / 1 |

All 20 rules, full constant/sigmoid search curves, selected indices/ties, piecewise counts/shrinkage and train-only logistic scaler/coefficients are stored in portable JSON. Downloaded states reproduce every scored prediction and dual weight.

## Complementarity and oracle diagnostics

Global wins 49.28% of rows and dual wins 50.72%; exact ties are 0.00%. Mean absolute prediction disagreement is 1.3063 years. Residual correlation is 0.8934; absolute-error correlation is 0.8352.

The label-informed hard endpoint oracle has MAE **2.1783**; the continuous convex oracle has MAE **2.1029**. These require each row's true age and are **nondeployable diagnostics**. They are excluded from the method table and all fit/selection APIs. Their apparent headroom is not evidence that these available inference features can learn it.

## Provenance and independent verification

Clean scientific source commit **`0fffa1d`** was pushed before real-data fitting. The study started at 18:05:24 UTC in independent Linux session/PID **38445**, parent PID 1, with CUDA hidden and four CPU threads. W&B tracking started before input validation/fitting. The parent 08E models, configs, outputs and historical notebook stayed unchanged.

**223 pre-execution tests passed.** They include direct held-label perturbation, actual fitter argument checks, deterministic grid ties/order, sparse-bin handling, single-class fallback, JSON replay and independent scalar search/logistic refits. Read-only input validation passed before fitting.

**All 16 new + 34 parent payloads verify, with five finished cloud runs.** The independent verifier refits all 20 rules from only their four meta-training folds, replays downloaded JSON and checks clean Git source bytes, environment, membership/group digests, every metric table, routing behavior, both oracles, complementarity and all 11 conditional intervals. The [published proof](stage08f-fusion-verification.json) is an exact copy of the completed controller proof.

| Artifact evidence | Value |
| :-- | :-- |
| Run | [9sr9nfbm](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/9sr9nfbm) |
| Numeric bundle | `orieabyanm-brawijaya-university/orie-dental-age-estimation/stage08f-dual-fusion-v1:v0` |
| SHA-256 of checksum manifest | `922aeeb78d4d64648a1fb740957cb61924909bf3c553fa646ff78daedda2870d` |

Individual predictions, full fitted states and run receipts remain in ignored project storage and private W&B. Git receives aggregate metrics, config/source, figures and the compact verification proof. No radiographs were uploaded.

## Interpretation and next decision

This bounded four-method family provides **small, uncertain additional gains over fixed 50/50**. Keep the existing fixed global+dual blend as the simple reference for the next matched study. Treat piecewise routing as an exploratory candidate, with all outcomes retained; no best-only post-hoc significance test, automatic promotion or full-OOF refit was performed. These results do not establish a universal ceiling for all possible fusion methods.

The estimates are validation-selected development OOF after repeated screening. Direct held labels are excluded from each fusion fit, but the base models have overlapping training-fold dependencies and checkpoint selection. These are not fully nested or untouched-test estimates. Conditional bootstrap intervals omit training, meta-fitting, configuration-selection and seed uncertainty. Secondary intervals are unadjusted. The historical holdout was already used by Notebook 06 and remains excluded.

08F is complete. The next historical branch is **08G / 08G.1 tail specialization and fold-correct explanations**. Audit its prior collapse/fallback behavior and freeze matched controls/acceptance rules before any new image training. No specialist, extra training seed or later experiment starts automatically.
