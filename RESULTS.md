# Experiment results

## Stage 04 CORAL UDA — running, final results pending

**Active, 2026-12-13:** [Stage 04 CORAL UDA](docs/results/2026-12-13-coral-screen-launch.md)
is running as one detached IIUM → FKG job, seed 20260903. It adds covariance
alignment to the completed style control using 308 unlabeled FKG adaptation
images; 75 disjoint evaluation images stay outside training. Source-only MAE
selects checkpoints. All 358 tests and restored A100 zero-weight parity preflight
pass. First epoch: source MAE **5.9422**, 62 real updates/6 AMP
skips; 540 target exposures cover all 308 adaptation images. The first cloud
checkpoint is verified. **Final target comparisons are pending.** [W&B vep5ww91](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/vep5ww91).

## Stage 04 intensity normalization — completed, source/target tradeoff

Only per-original-image percentile 1–99% + CLAHE preprocessing changes;
raw crop geometry, baseline augmentation, seed 20260903, low learning rates,
split and source-only checkpoint selection stay fixed. Raw/style models are
reused unchanged. No style+normalization combination is trained.

| Measure | Raw control | Style reference | Normalized |
| :-- | --: | --: | --: |
| FKG target macro MAE | 6.3763 | 5.6879 | **5.1722** |
| FKG target overall MAE | 5.2965 | 4.6316 | **4.0152** |
| IIUM source MAE | 3.1835 | **3.0714** | 3.5013 |
| IIUM source macro MAE | 3.9845 | **3.7586** | 4.5346 |

The primary normalized-minus-raw target macro-MAE difference is **−1.2041
years**, conditional paired-group 95% interval **[−1.8007, −0.5961]**.
Source MAE worsens by **+0.3178**, interval **[+0.0827,+0.5301]**. Against
style, target overall MAE improves by −0.6164, interval [−1.0683,−0.1877],
but macro-MAE difference −0.5158 has interval **[−1.0718,+0.0340]**, crossing
zero. Seven comparisons are secondary/unadjusted. Target adult bins improve;
both younger-bin errors worsen. Bias remains −2.2802 and 45+ macro MAE 11.8418.

Source selects epoch **10**, early stopping at **15**; target scored only
after selection. **36 min 08 s**, 1,014 real updates/six AMP skips. All **336
pre-execution tests**, A100 preflight, 15-epoch independent reconstruction
and **53 restored payloads / five finished cloud runs** verify. Completed
2026-12-12, rechecked/published 2026-12-13. Conditional intervals omit seed/
selection/adaptive-history uncertainty; one-seed previously evaluated
development data. All three models retained; no automatic promotion or further
training, additional seed, full CV or historical-holdout evaluation.

**[Full report](docs/results/2026-12-12-normalization-screen.md) · [Protocol](docs/normalization-screen-protocol.md) · [Proof](docs/results/normalization-screen-verification.json) · [W&B uok31fwh](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/uok31fwh)**

![Source learning and target age-bin errors](docs/assets/normalization-screen.svg)

## Stage 04 photometric style screen — completed

Only training brightness/contrast/gamma changes against recovered control
vvse0sii. Original pretrained restart, backbone LR 3e-6/head 2e-4, seed
20260903, dual-view geometry, split and source-only selection stay fixed.

| Measure | Control | Style | Role |
| :-- | --: | --: | :-- |
| FKG target macro MAE | 6.3763 | **5.6879** | Primary |
| FKG target overall MAE | 5.2965 | **4.6316** | Secondary |
| IIUM source MAE | 3.1835 | **3.0714** | Secondary |
| IIUM source macro MAE | 3.9845 | **3.7586** | Secondary |

The primary difference is **−0.6883 years**, conditional paired-group 95%
interval **[−1.0880, −0.2414]**; 998/1,000 valid macro draws. Target MAE
difference is −0.6649, interval [−0.9599,−0.3845]. Both source intervals
cross zero. Checkpoints are selected by IIUM source MAE alone: style epoch
14, early stopping at 19 epochs. FKG target is scored afterwards, on the
same previously evaluated 75 development images. Target bias **−3.4382**
and 45+ macro MAE **12.5822** show residual limitations.

**33 min 38 s** end to end, 1,286 real updates/six AMP skips; all **311
pre-execution tests**, A100 preflight, independent 19-epoch reconstruction
and **38 restored payloads / four finished cloud runs** verify. Intervals
condition on selected checkpoints and omit seed/selection/adaptive-history
uncertainty. One seed, no historical holdout or automatic further training.

**[Full report](docs/results/2026-12-12-style-screen.md) · [Protocol](docs/style-screen-protocol.md) · [Proof](docs/results/style-screen-verification.json) · [W&B 5293j7yo](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/5293j7yo)**

![Source learning and target age-bin errors](docs/assets/style-screen.svg)

## IIUM source-only LR intervention — completed, recovery criteria pass

Only backbone LR changes **3e-5 → 3e-6**, with the failed control preserved.
The original trainer, head LR 2e-4, seed 20260903, data and selection stay fixed.

| Population | N | Control MAE | New MAE | New prediction SD |
| :-- | --: | --: | --: | --: |
| IIUM source validation | 270 | 10.2570 | **3.1835** | 12.4755 |
| FKG UB target | 75 | 9.7021 | **5.2965** | 9.6026 |

Epoch 20 is selected after 20 epochs, 1,354 updates/six AMP skips. The source
prediction SD stays ≥10.709 years throughout training, meeting the ≥1-year
guard. MAE improves 7.1309 years over the source-training median, exceeding
the ≥0.5-year guard. Primary source MAE difference versus failed control is
**−7.0735 years**, conditional grouped interval **[−8.2144, −6.0034]**.
This is an exploratory, single-seed follow-up with validation-selected
checkpoints and previously evaluated target data; uncertainty omits adaptive
selection/training variation. FKG bias **−4.2754** and 45+ macro MAE **13.8801**
show remaining transfer limitations.

37 min 47 s end to end; 296 pre-execution tests/preflight and all independent
checks pass. **37 restored payloads / four finished cloud runs** rechecked.
No additional seed, FKG training, full CV or historical-holdout evaluation.

**[Full report](docs/results/2026-12-12-iium-lr-repair.md) · [Protocol](docs/iium-lr-repair-protocol.md) · [Proof](docs/results/iium-lr-repair-verification.json) · [W&B 6qyblmf3](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/6qyblmf3)**

![Source-learning curves](docs/assets/iium-lr-repair.svg)

## Saved cross-site checkpoint audit — completed

FP32 inference preserves IIUM's near-collapse. These are **the same 270 IIUM
fold-0 images**: source validation for IIUM, already-scored target for FKG.

| Saved state | AMP MAE | FP32 MAE | AMP prediction SD | FP32 prediction SD |
| :-- | --: | --: | --: | --: |
| IIUM best, epoch 1 | 10.257008 | 10.256901 | 0.00217560 | 0.00200140 |
| IIUM last, epoch 6 | 10.448387 | 10.448336 | 0 | 0.00009551 |
| FKG best, epoch 15 | 4.887529 | 4.887764 | 12.09413635 | 12.09464079 |

On 12 hash-selected IIUM training images, image-to-image feature variation
shrinks at stages 2–3, before the regression head. IIUM-best global pooled
coordinate SD is 0.754% of pretrained; IIUM-last 0.0475%. Source-age buffers
and AdamW counters match; bounded gradients remain connected/finite.
This localizes the representation failure; a causal training explanation
needs a controlled intervention. FP32 inference does not rule out effects
incurred during AMP training.

282 pre-execution tests pass; 1,620 predictions, 192 matrices and ten restored
numeric payloads independently verify. All four complete model states remain
unchanged. No new optimizer update, seed, holdout or rescue training.

**[Full report](docs/results/2026-12-12-cross-site-collapse-audit.md) · [Protocol](docs/cross-site-collapse-audit-protocol.md) · [Proof](docs/results/cross-site-collapse-audit-verification.json) · [W&B bo6zqusa](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/bo6zqusa)**

## Source-only cross-site screening — completed, IIUM model near-collapse

Dual-view DINOv3, seed 20260903, original external pretrained initialization.
Only source validation selects checkpoints; held target scoring follows.
These are direction-specific development subsets, separate from mixed-site OOF.

| Direction | Source MAE | Target MAE | Target macro MAE | Source / target prediction SD |
| :-- | --: | --: | --: | :-- |
| FKG UB → IIUM | 2.2762 | 4.8875 | 5.9495 | 13.4851 / 12.0941 |
| IIUM → FKG UB | 10.2570 | 9.7021 | 13.7362 | 0.002176 / 0.002150 |

The reverse model predicts nearly the same age already on its source cohort;
its result cannot establish learned transfer performance or site difficulty.
Both predeclared direction-specific macro intervals versus the median baseline
are below zero, including this failed model: a constant prior can beat another
constant on a new population. The failure is preserved and its cause remains
unestablished at screen completion. The subsequent audit above confirms
FP32 persistence and localizes feature shrinkage; no rescue has been run.

26 epochs (20 FKG / six IIUM), 802 updates / six AMP skips, approximately
29 min 40 s. All 277 pre-launch tests/preflight passed; 41 restored payloads
and four finished cloud runs verify independently. No holdout, new seed or
subsequent training suite.

**[Full report](docs/results/2026-12-12-cross-site-screen.md) · [Protocol](docs/cross-site-screen-protocol.md) · [W&B ub4ihaxg](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ub4ihaxg)**

![Source learning diagnostic curves](docs/assets/cross-site-source-learning.svg)

## Stage 08G.1 matched tail continuation — completed, both arms fall back

Two matched five-epoch fold-0 arms, seed 20260903, from the identical verified
08E base. These are **345-image fold-0 scores**, separate from full OOF below.

| Model | MAE | 45+ macro MAE | Final decision |
| :-- | --: | --: | :-- |
| Unchanged base | 2.5247 | 6.3074 | Reference |
| Best-safe LDS-only candidate (epoch 3) | 2.6261 | 6.3455 | Reject; return base |
| Best-safe mild-tail candidate (epoch 4) | 2.6421 | 6.6285 | Reject; return base |

Neither arm has a safe epoch meeting the ≥0.10-year tail improvement threshold.
Mild-tail epoch 3 improves tail error but violates the overall-MAE guard.
Both final model tensors/predictions equal the base; all six guarded paired
differences and conditional intervals are zero as a consequence of fallback.
This does not establish equivalence of the trained candidates. All 252 tests
and the A100 preflight passed; ten independent epoch reconstructions and
**59 restored payloads / six finished cloud runs** verify. Runtime: 28 minutes.
Private fold-correct CAM panels were generated; no radiographs uploaded,
holdout evaluated, additional seed or full specialist CV launched.

**[Full report](docs/results/2026-12-12-tail-screen.md) · [Frozen protocol](docs/tail-screen-protocol.md) · [W&B zq4odem6](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/zq4odem6)**

## Stage 08F cross-fitted global/dual fusion — completed

Four methods use saved 08E predictions, with 20 rule fits over the five
existing grouped folds, seed 20260903. CPU only; no image retraining or
full-OOF refit. The single primary comparison is logistic minus fixed 50/50.

| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: |
| Global ConvNeXt | 2.7593 | 4.1171 | 3.5520 | 6.6129 |
| Dual-view | 2.7528 | 4.0429 | 3.4911 | 6.5093 |
| Fixed global+dual 50/50 | 2.6805 | 3.9696 | 3.4501 | 6.4879 |
| Historical fixed sigmoid | 2.7602 | 4.1056 | 3.4972 | 6.4513 |
| CF constant weight | 2.6836 | 3.9675 | 3.4509 | 6.4908 |
| CF piecewise gate | **2.6703** | 3.9688 | **3.4262** | 6.4200 |
| CF capped sigmoid | 2.6792 | 3.9711 | 3.4279 | **6.4146** |
| CF logistic gate | 2.6788 | **3.9594** | 3.4551 | 6.5186 |

Primary logistic minus fixed: **−0.0017 years**, conditional grouped CI
**[−0.0072,+0.0021]**, crossing zero. Piecewise minus fixed is **−0.0102**,
secondary CI **[−0.0234,+0.0034]**, also crossing zero. All four intervals
against fixed cross zero; their secondary comparisons are unadjusted.
The fixed blend remains the simple reference; piecewise is exploratory.

All 20 downloaded portable rules replay, independent scalar searches/logistic
refits and all tables/11 intervals match. **16 new + 34 parent payloads**
verify; all five cloud runs finished; 223 pre-execution tests passed. Runtime
was approximately 36 seconds including cloud restore and verification.
These remain development estimates with inherited base-OOF dependencies.

**[Full report](docs/results/2026-12-11-stage08f-fusion.md) · [Frozen protocol](docs/stage08f-fusion-protocol.md) · [W&B 9sr9nfbm](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/9sr9nfbm)**

![Cross-fitted global/dual fusion and conditional intervals](docs/assets/dual-fusion.svg)

## Stage 08E matched representation five-fold CV — completed

Eight new sequential jobs and two verified 08C fold-0 reuses cover all
1,727 development images, with training seed 20260903. Both representations
use the frozen 320 × 640/low-LR recipe; all fusion parameters are fixed.

| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: |
| DINOv3 stretch 256 | 2.8154 | 4.2761 | 3.7107 | 7.0195 |
| DINOv3 letterbox 320 | 2.8728 | 4.4030 | 3.7456 | 7.1243 |
| DINOv3 dual-view 320 | 2.7528 | 4.0429 | 3.4911 | 6.5093 |
| Global ConvNeXt 50/50 | 2.7593 | 4.1171 | 3.5520 | 6.6129 |
| Stretch + dual 50/50 | 2.7092 | 4.0352 | 3.5317 | 6.7050 |
| Global + dual 50/50 | **2.6805** | **3.9696** | **3.4501** | 6.4879 |
| Historical fixed sigmoid | 2.7602 | 4.1056 | 3.4972 | **6.4513** |

Primary dual minus letterbox: **−0.1200 years**, conditional grouped CI
**[−0.2094, −0.0372]**. Dual improves four of five folds. Fixed global+dual
improves the global control in every fold: pooled delta **−0.0787**,
secondary conditional CI **[−0.1203, −0.0363]**. Its interval versus dual is
also below zero. The historical gate has higher MAE than the fixed blend.
All secondary intervals are unadjusted and omit fitting/selection uncertainty.

The new blend's point estimate is 0.0382 below the earlier simplex's 2.7188;
that cross-family comparison is contextual, not a predeclared paired test.
All **141 restored payloads**, seven formulas, metric tables and nine
intervals verify; all 15 cloud runs finished. The eight new jobs completed
20 epochs each. These remain development estimates after fold-0 screening.

**[Full report](docs/results/2026-12-11-representation-fivefold.md) · [Frozen protocol](docs/representation-cv-protocol.md) · [W&B 1eu04w0t](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/1eu04w0t)**

![Five-fold representation and fixed fusion results](docs/assets/representation-fivefold.svg)

## Stage 08D grouped expert gating — completed

Four rule families were cross-fitted on saved stretch/dual-view predictions,
with five grouped meta folds inside the same 345-row development fold 0.
Seed 20260903, CPU only, no new image training. The primary question was
sigmoid routing versus a learned constant-weight control, frozen before fitting.

| Method | MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: |
| Stretch | 2.5871 | 3.7822 | 3.6212 | 7.1307 |
| Dual-view | 2.5247 | 3.6160 | **3.3303** | **6.3074** |
| Fixed 50/50 | 2.4970 | 3.6149 | 3.4254 | 6.6850 |
| CF constant weight | 2.5127 | 3.6305 | 3.4351 | 6.6719 |
| CF age-bin gate | 2.5499 | 3.6691 | 3.4830 | 6.7381 |
| CF sigmoid gate | **2.4935** | 3.5853 | 3.3478 | 6.4077 |
| CF linear gate | 2.4937 | **3.5818** | 3.3429 | 6.3942 |

Primary sigmoid minus constant: **−0.0192 years**, conditional grouped CI
**[−0.0549,+0.0179]**, crossing zero. The secondary gain over fixed 50/50 is
only **−0.0035**, CI **[−0.0407,+0.0304]**. Age-bin routing worsens both mixing
controls; all outcomes are retained. The extra value of age routing is uncertain.

All **20 downloaded JSON rules** replay, independent scalar search curves and
all 15 conditional comparisons match. All **14 new + 48 parent payloads**
verify, six cloud runs finished, and 177 pre-analysis tests passed. These
single-fold screening results are separate from pooled OOF comparisons below.

**[Full report](docs/results/2026-12-11-stage08d-gating.md) · [Frozen protocol](docs/stage08d-gating-protocol.md) · [W&B ellzar2c](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ellzar2c)**

![Expert-gating results and conditional intervals](docs/assets/expert-gating.svg)

## Stage 08C representation screening — completed

Four ConvNeXt-Tiny DINOv3 input/fusion variants use the same development
fold 0 (1,382 train / 345 validation), training seed 20260903 and low-LR recipe.
The stretch-256 control is reused after exact parity checks; letterbox-256,
letterbox-320 and shared-backbone dualview-320 train sequentially in a detached
queue. All three new jobs completed 20 epochs; all 48 restored payloads verify.

| Variant | MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: |
| Stretch 256 | 2.5871 | 3.7822 | 3.6212 | 7.1307 |
| Letterbox 256 | 2.6369 | 3.8295 | 3.7016 | 7.2994 |
| Letterbox 320 | 2.6428 | 3.7882 | 3.6443 | 7.1887 |
| Dual-view 320 | **2.5247** | **3.6160** | **3.3303** | **6.3074** |

Dual-view's best checkpoint is epoch 16. Its primary difference versus
letterbox-320 is **−0.1181 years**, conditional grouped CI
**[−0.2516,+0.0082]**, crossing zero. All five predeclared intervals cross zero.

This is single-fold screening; compare its variants on those same 345 rows.
The earlier pooled five-fold OOF scores below are a separate evaluation.

**[Full report](docs/results/2026-12-11-representation-screen.md) · [Frozen protocol](docs/representation-screen-protocol.md) · [Summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/yo4nlvx4)**

![Representation screening results](docs/assets/representation-screen.svg)

## Stage 08B calibration, stacking and gating — completed

Six fixed-budget methods were cross-fitted on the existing OOF inputs, with
train-only features/scalers and seed 20260903 on every stochastic fit. No new
image model was trained. The single primary comparison was logistic gate
versus fixed 50/50, frozen before scoring.

| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: |
| Existing three-model simplex | **2.7188** | **4.0545** | 3.5216 | 6.5914 |
| Fixed 50/50 | 2.7593 | 4.1171 | 3.5520 | 6.6129 |
| Affine calibration | 2.7727 | 4.1024 | **3.4487** | **6.2129** |
| Huber calibration | 2.7651 | 4.1116 | 3.5233 | 6.4943 |
| Predicted-age weights | 2.7436 | 4.0972 | 3.5423 | 6.6232 |
| Logistic gate | 2.7459 | 4.0957 | 3.5565 | 6.6816 |
| HGB two models | 2.8263 | 4.2411 | 3.5887 | 6.5633 |
| HGB three models | 2.8076 | 4.1974 | 3.5781 | 6.5725 |

Logistic gate − fixed is **−0.0133 years**, conditional paired group-bootstrap
95% CI **[−0.0229, −0.0047]**, with lower MAE on all five folds. The gain is
small and the gate remains above the existing three-model simplex's MAE.
No new method beats that simplex in pooled MAE. Affine calibration improves
older-age error at a cost to overall MAE; nonlinear HGB stacking underperforms
fixed 50/50. All methods and the 12 unadjusted secondary comparisons are kept.

All **30 downloaded model/rule states** replay correctly; independent refits
on the four training folds match. All **13 new + 66 parent payloads** verify,
seven cloud runs finished, and 149 pre-analysis tests passed. These remain
conditional development estimates with base-OOF/selection dependencies.

**[Complete report](docs/results/2026-12-10-stage08b-smart.md) · [W&B 0n946w7h](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/0n946w7h) · [Frozen protocol](docs/stage08b-smart-protocol.md)**

![Stage 08B results](docs/assets/stage08b-smart.svg)

## Stage 08A three-model simplex — completed

Add the existing EfficientNet-B0 OOF predictions to the low-LR ConvNeXt pair.
Search 231 nonnegative weight triples at step 0.05, using the other four folds
for each held fold. A matched two-model control restricts the same grid to
EfficientNet weight zero. The original two-model step-0.01 results are reused.

| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE | Composite |
| :-- | --: | --: | --: | --: | --: |
| Fixed 50/50 | 2.7593 | 4.1171 | 3.5520 | 6.6129 | 3.1556 |
| Prior two-model CF-MAE, step .01 | 2.7478 | 4.1300 | 3.5712 | 6.7154 | 3.1595 |
| Matched two-model MAE, step .05 | 2.7475 | 4.1288 | 3.5678 | 6.7043 | 3.1577 |
| **Three-model MAE, step .05** | **2.7188** | **4.0545** | **3.5216** | **6.5914** | **3.1202** |

The primary difference versus the matched pair is **−0.0288 years**, conditional
group-bootstrap 95% CI **[−0.0604, +0.0041]**, crossing zero. The secondary
difference versus fixed 50/50 is −0.0405, CI [−0.0757, −0.0041], without
multiplicity adjustment. These are conditional development estimates; earlier
selection and model/weight estimation uncertainty are excluded.

EfficientNet receives 20–35% weight, with lower held MAE in four of five folds
versus the matched pair. Fold 3 worsens and is retained. Its native-head/common-LR
recipe differs from the standardized-head/low-LR ConvNeXt recipe. No new image
training or additional seed was run. All **14 new + 52 parent payloads** verified,
six cloud runs finished, and 129 pre-analysis tests passed.

**[Complete report](docs/results/2026-12-10-stage08a-three-model.md) · [W&B empfpc2h](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/empfpc2h) · [Frozen protocol](docs/stage08a-three-model-protocol.md)**

![Three-model simplex ensemble results](docs/assets/stage08a-three-model.svg)

## Stage 08A cross-fitted scalar weights — completed

Two scalar-weight methods use the same base OOF inputs and five folds as the
fixed 50/50 branch. For each held fold, weights are learned on the other four
folds only. No new image models or extra training seeds are run.

| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE | Composite |
| :-- | --: | --: | --: | --: | --: |
| Fixed 50/50 | 2.7593 | **4.1171** | **3.5520** | **6.6129** | **3.1556** |
| CF-MAE | **2.7478** | 4.1300 | 3.5712 | 6.7154 | 3.1595 |
| CF-Composite | 2.7516 | 4.1225 | 3.5613 | 6.6669 | 3.1564 |

The primary CF-MAE − fixed difference is **−0.0115 years**, conditional paired
group-bootstrap 95% CI **[−0.0301, +0.0069]**, crossing zero. CF-Composite's
interval versus fixed also crosses zero. The small pooled MAE gains accompany
worse RMSE, macro/composite and older-age results; fixed 50/50 remains the
simple reference. This is development cross-fitting, not fully nested or
independent confirmation.

All **12 new and 30 parent restored payloads** match their SHA-256 manifests;
four cloud runs are finished. Independent scalar search/predictions, metric
tables and grouped bootstrap match; 113 pre-analysis tests passed.

**[Complete report](docs/results/2026-12-10-stage08a-crossfit.md) · [W&B h0i6citq](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/h0i6citq) · [Frozen protocol](docs/stage08a-crossfit-protocol.md)**

![Cross-fitted scalar ensemble results](docs/assets/stage08a-crossfit.svg)

## Stage 08A fixed 50/50 blend — completed

The two matched low-LR ConvNeXt OOF inputs are combined with fixed float64
50/50 weights, with no clipping or parameter fitting. All 1,727 development
images and base folds remain unchanged.

| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: |
| DINOv3 | 2.8154 | 4.2761 | 3.7107 | 7.0195 |
| ImageNet | 3.0250 | 4.3365 | 3.7119 | **6.5670** |
| **Fixed 50/50** | **2.7593** | **4.1171** | **3.5520** | 6.6129 |

The gain over DINOv3 is **0.0562 years**, with conditional paired
group-bootstrap 95% CI for blend − DINOv3 **[−0.1117, +0.0035]**. It crosses
zero; the small point-estimate improvement is not established as robust.
The blend improves MAE in four of five folds and is worse on fold 0.

The label-informed hard-selection oracle reaches 2.1521 MAE but is explicitly
nondeployable and never enters prediction exports or method selection. The
fixed branch and all 14 restored payloads verified; no learned-weight search
or new model training was performed.

**[Complete report](docs/results/2026-12-10-stage08a-fixed.md) · [W&B vjd6d8t5](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/vjd6d8t5) · [Frozen protocol](docs/stage08a-fixed-protocol.md)**

![Stage 08A fixed-ensemble results](docs/assets/stage08a-fixed.svg)

## Matched low-LR ConvNeXt — completed five-fold OOF

Completed **2026-12-10, 09:01:48 UTC**: eight new jobs, two reused fold-0
results, one training seed **20260903**, and **1,727 exact frozen development
members** per model. Both use backbone LR 3e-5, head LR 2e-4 and the same
standardized head/target. This is separate from the native-head/common-LR
comparison below.

| Pretraining | OOF MAE | RMSE | R² | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: | --: |
| **DINOv3** | **2.8154** | 4.2761 | 0.9087 | 3.7107 | 7.0195 |
| ImageNet | 3.0250 | 4.3365 | 0.9061 | 3.7119 | **6.5670** |

DINOv3 has lower MAE in all five folds, with no constant-output failure in
saved epoch evaluations. ImageNet retains lower 45+ macro error. The pooled
MAE difference (ImageNet − DINOv3) is +0.2096 years, conditional group-bootstrap
95% CI [+0.1132, +0.3202]. This interval excludes training/selection uncertainty;
one training seed and earlier fold-0 exploration limit the claim.

All 13 model/OOF/summary runs are finished remotely, and **126 restored payload
SHA-256 values match**. The fixed and two-model scalar cross-fitted stage-08
branches subsequently completed as reported above; no additional training
seeds have been run.

**[Complete report](docs/results/2026-12-10-convnext-lr-fivefold.md) · [W&B summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ibxdjuez) · [Protocol](docs/convnext-lr-cv-protocol.md)**

![Matched low-LR five-fold OOF](docs/assets/convnext-lr-fivefold.svg)

## Original shared-recipe six-backbone study

**The six-backbone study completed on 2026-12-07.** Thirty native fold results, six frozen probes and four head/target diagnostics are complete; five EfficientNet folds were reused. All runs use training seed **20260903** and exclude the historical holdout.

| Backbone / pretraining | Five-fold OOF MAE, years |
| :-- | --: |
| ConvNeXt-Tiny · ImageNet | 2.8927 |
| DenseNet-121 · ImageNet | 2.9971 |
| EfficientNet-B0 · ImageNet | 3.0336 |
| ResNet-50 · ImageNet | 3.1214 |
| ViT-S/16 · DINOv3 | 6.5754 |
| ConvNeXt-Tiny · DINOv3 | 10.6616 |

**[Full backbone report](docs/results/2026-12-07-backbone-study.md) · [W&B final study](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/b5n9c3kq) · [Frozen study](configs/backbone-study.yaml)**

![Completed six-backbone OOF comparison](docs/assets/backbone-study-oof.svg)

ConvNeXt ImageNet has the lowest pooled MAE; EfficientNet has lower RMSE and older-age errors. Both DINOv3 native runs perform poorly under this common recipe. The ViT fold-0 head/target diagnostic improves to 3.1297 MAE, while ConvNeXt DINOv3 remains collapsed. The single-fold diagnostics and probes remain separate from the primary ranking. See the full report for limits and artifact verification.

**Follow-up technical audit:** [2026-12-10 DINOv3 findings](docs/results/2026-12-10-dinov3-collapse-audit.md)
locate near-collapse in the saved ConvNeXt representation even in FP32.
Matched short-run controls show strong backbone-LR sensitivity. This adds no
validation/model-ranking scores and leaves the primary results above intact.

## Controlled LR follow-up — fold 0 only

The two runs completed on **2026-12-10 at 06:54 UTC**. The standardized
head/target, head LR 2e-4, seed 20260903, split, inputs and training budget are
fixed; only backbone LR changes. Each result uses 345 development validation
images. These are separate from the native-head five-fold OOF table above.

| ConvNeXt-Tiny pretraining | Control MAE, backbone LR 2e-4 | Follow-up MAE, backbone LR 3e-5 |
| :-- | --: | --: |
| DINOv3 | 10.2005 | **2.5871** |
| ImageNet | **2.7140** | 3.0140 |

DINOv3's predictions remain variable throughout all 20 epoch evaluations;
its selected epoch is 18. ImageNet stops at epoch 18 and selects epoch 13.
Lower LR helps DINOv3 on this fold and harms ImageNet. Five-fold confirmation
subsequently completed under its [separate frozen protocol](docs/convnext-lr-cv-protocol.md);
multi-seed robustness remains deferred. All three fold-0 W&B runs finished;
five restored bundles, including both controls, pass 43 payload checksums.

**[Complete report](docs/results/2026-12-10-convnext-lr-followup.md) · [W&B summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/3a785661) · [Frozen protocol](docs/convnext-lr-followup.md)**

![Controlled fold-0 backbone LR results](docs/assets/convnext-lr-followup.svg)

The five-fold continuation reused both completed low-LR fold-0 runs and added
exactly eight fold-1–4 jobs. Its full OOF results are reported above. Stage 08A
and additional training seeds were not launched by the queue.

## Completed EfficientNet baseline
**EfficientNet-B0 five-fold baseline completed on 2026-12-07.**
Every one of the 1,727 development images has exactly one OOF prediction.
The historical holdout was excluded.

| Pooled development metric | Result |
| :-- | --: |
| MAE | **3.0336 years** |
| RMSE | 4.3955 years |
| R² | 0.9035 |
| Bias, prediction − target | −0.2326 years |
| Macro age-bin MAE | 3.7688 years |
| Within ±5 years | 81.24% |
| Fold-specific train-median dummy MAE | 10.6651 years |

**[Full report](docs/results/2026-12-07-baseline-fivefold.md) ·
[W&B OOF summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/7i7qdddo) ·
[Frozen protocol](docs/baseline-cv-protocol.md) ·
[Training configuration](configs/baseline.yaml)**

![Baseline OOF errors by fold, age, and source](docs/assets/baseline-fivefold-oof.svg)

## Five completed folds

| Fold | Validation images | MAE, years | Selected / completed epoch | W&B run |
| :-- | --: | --: | --: | :-- |
| 0 | 345 | 2.7152 | 20 / 20 | [e94464b8](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e94464b8) |
| 1 | 348 | 2.9356 | 16 / 20 | [55ce3a6d](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/55ce3a6d) |
| 2 | 343 | 2.9074 | 13 / 18 | [cf5af2f4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/cf5af2f4) |
| 3 | 346 | 3.5390 | 4 / 9 | [956f64ce](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/956f64ce) |
| 4 | 345 | 3.0696 | 19 / 20 | [de3d60f2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/de3d60f2) |

Fold 0 reuses the [first server baseline](docs/results/2026-12-07-baseline-fold0.md);
folds 1–4 were trained once each. Fold 1's artifact upload was recovered from
its original files without retraining. Folds 3–4 use an
[audited, pixel-equivalent resize cache](docs/pixel-cache-execution.md), under
an explicit execution amendment; the scientific configuration is preserved.
All five model bundles and the aggregate OOF bundle were downloaded from W&B
and every listed checksum matched. The final local suite passed 36 tests.

Each fold's validation MAE also selects its checkpoint, so this is a
**development estimate**. It uses confirmed historical 07B folds with a
different model recipe. Historical recovered scores are documented separately;
this result does not establish an exact 07B reproduction or a new holdout score.
Errors increase at older ages: 60+ MAE is 8.3532 years (58 images), with
bias −7.2414 years. See the full report for subgroup results and limitations.

## Find the local files

All paths below are relative to this repository on the server:

```text
runs/baseline-efficientnet-fivefold-v1/
├── status.json                Completed fold IDs and their directories
├── protocol.json              Original frozen study specification
├── execution-amendment.json   Audited cache execution specification
├── logs/                      Training, controller, and recovery logs
└── aggregate/
    ├── oof_predictions.csv    All 1,727 per-image validation predictions
    ├── metrics.json           Pooled model and dummy metrics
    ├── fold_metrics.csv       Five fold summaries
    ├── subgroup-metrics.json  Age-bin and source metrics
    ├── input-runs.json        Source directories, Git revisions, checksums
    ├── provenance.json        Aggregation environment and source identity
    ├── checksums.json         Ten payload SHA-256 values
    └── result.json            Completion status and W&B artifact reference

runs/<timestamp>-baseline-efficientnet-development-f<fold>-<run-id>/
├── best.pt / last.pt          Selected / final full-state checkpoint
├── history.csv                Epoch metrics and timing
├── validation_predictions.csv
├── config.json / provenance.json
├── best-metrics.json / subgroup-metrics.json / dummy-validation.json
└── checksums.json / result.json

artifacts/restored/<run-id>/RESTORE_VERIFICATION.json
```

The aggregate directory also contains the protocol, execution amendment,
cache audit, and augmentation equivalence proof. Exact per-fold directories
are recorded in `status.json` and `aggregate/input-runs.json`.

`runs/`, `data/`, and `artifacts/` are excluded from Git. They exist locally
but do not appear in the GitHub file browser; some editor search views may
also hide ignored files. Git contains source, configurations, aggregate
figures, and reports. Private W&B holds versioned model and numerical bundles.
All project data, outputs, caches, and recovered artifacts remain inside this
repository. See the [storage guide](docs/operations.md#workspace-storage).

For earlier milestones and Kaggle results, see the
[experiment ledger](docs/experiment-ledger.md),
[fold 0 report and training curves](docs/results/2026-12-07-baseline-fold0.md),
and [historical recovery report](docs/legacy-recovery.md).
