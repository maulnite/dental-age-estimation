# Research map

The source is 21 executed Kaggle notebooks supplied on 2026-12-07. Historical
scores below are recovered from saved notebook text outputs, not rerun here.
The notebooks contain references to CSVs/checkpoints, but those files were not
present in this workspace at intake. Subsequently, 07B/08E OOF predictions and
15 checkpoint files from 08G.1 were recovered from Kaggle, checksummed, and
backed up to the new private W&B workspace. Historical MAEs were recomputed
and all development fold memberships matched. See [recovery details](legacy-recovery.md).

| Stage | Notebook | Purpose / dependency |
| :-- | :-- | :-- |
| 00 | `00-dataset-forensics-leakage-audit` | Metadata integrity, exact hashes, pHash candidates, initial split |
| 01 | `01-strong-baseline-age-regression` | CLEAN V2; EfficientNet-B0 and ConvNeXt-Tiny baseline |
| 01.5 | `01-5-image-quality-modality-audit` | Label-independent image QC; manual exclusion candidates |
| 02 | `02-scanner-shortcut-anatomy-ablation` | CLEAN V3; full / masked / anatomy / border views |
| 03 | `03-cross-site-generalization-stress-test` | FKG ↔ IIUM transportability |
| 04 | `04-domain-robust-age-regression` | Style augmentation, CORAL, DANN; IIUM → FKG |
| 04.5 | `04-5-domain-mechanism-ablation` | Separate GRL from target BatchNorm exposure |
| 05 | `05-age-imbalanced-regression` | Huber, LDS sampling/weighting, balanced MSE |
| 06 | `06-final-frozen-model-holdout` | Frozen EfficientNet recipe and historical holdout evaluation |
| 07A | `07a-pretrained-backbone-foundation-screening` | Backbone/pretraining screening |
| 07A.1 | `07a1-pretraining-fairness-dinov3-rescue` | Frozen features and fair fine-tuning |
| 07B | `07b-5fold-backbone-pretraining-confirmation` | Five-fold development OOF for three backbones |
| 08A | `08a-oof-error-complementarity-crossfitted-ensemble` | Complementarity, 50/50 ConvNeXt ensemble |
| 08B | `08b-crossfitted-smart-stacking-ageaware-gating` | Second-level stacking and age-aware gates |
| 08C | `08c-v2-stable-head-representation-screening` | Resolution, aspect, and dual-view screening; W&B |
| 08C recovery | `08c-recovery-saved-runs-postprocessing` | Recover 8 saved runs after categorical groupby failure |
| 08D | `08d-crossfitted-ageaware-expert-gating` | Gate screening on 291 validation images |
| 08E | `08e-5fold-dualview-fixed-ageaware-moe-wandb` | Full development dual-view OOF; exact 07B folds |
| 08F | `o8f-crossfitted-dual-fusion-optimization` | Second-level cross-fitted fusion; filename typo preserved |
| 08G | `08g-tailaware-dualview-oof-gradcam-wandb` | Tail-aware sampling, OOF Grad-CAM; one fold collapsed |
| 08G.1 | `08g1-staged-tail-specialization-guardrails-gradcam` | Stable base, guarded specialist, fold-correct Grad-CAM |

```mermaid
flowchart LR
    A[00 data audit] --> B[01 baseline]
    B --> C[01.5 QC → CLEAN V3]
    C --> D[02 shortcuts → 03 cross-site]
    D --> E[04 / 04.5 domain mechanisms → 05 LDS]
    E --> F[06 historical holdout opened]
    C --> G[07A / 07A.1 screening → 07B OOF]
    G --> H[08A / 08B ensembles]
    H --> I[08C / 08D representation and gate screening]
    I --> J[08E dual-view OOF → 08F fusion]
    J --> K[08G failed tail run → 08G.1 guarded fallback]
```

## Historical anchors

| Experiment | Evaluation population | Notebook-reported MAE (years) | Interpretation |
| :-- | :-- | --: | :-- |
| 06 EfficientNet + style + LDS | 288 historical holdout images | 3.232 | 95% CI [2.842, 3.662]; holdout already evaluated |
| 07B DINOv3 ConvNeXt | 1,727 development OOF images | ≈2.989 | Single model; compare within the same folds |
| 08A global 50/50 ConvNeXt | Development OOF | ≈2.8902 | Strong global reference |
| 08E dual-view | Development OOF | 2.8841 | Complementary representation |
| 08E global + dual 50/50 | Development OOF | 2.7986 | Simple ensemble reference |
| 08F cross-fitted logistic fusion | Development OOF | 2.7896 | Δ CI vs 50/50 [-0.0224, 0.0020] crosses zero |
| 08G tail-aware model | Development OOF | 5.3901 | Fold 4 collapsed; not a successful specialist |
| 08G.1 staged/fallback | Development OOF | 2.9358 | 0/5 folds accepted Stage B; equals retrained base |
| 08G.1 75% prior + 25% base | Development OOF | 2.7824 | Δ CI [-0.0358, 0.0034] crosses zero; blend selection is exploratory |

Notebook 08G.1 does **not** establish a successful tail specialist. The small
ensemble gains are hypotheses for confirmation, not proof of improvement.
Historical `AdultTailMAE` uses the 30–45, 45–60, and 60+ bins; the 45+ sampler
emphasis is a separate definition. See [metric definitions](metrics.md).

## Reproduction order

**Updated decision, 2026-12-07:** new server experiments reproduce methods
under a [shared comparison protocol](comparison-protocol.md), following Orie's
authorization to harmonize seeds and other controls. The historical stage map
above is preserved; exact historical recipe replay is optional and separately
labelled. Stages 1–4 below are complete. The [DINOv3 technical audit](results/2026-12-10-dinov3-collapse-audit.md)
and [two-model fold-0 LR follow-up](results/2026-12-10-convnext-lr-followup.md)
led to the authorized [matched low-LR five-fold continuation](convnext-lr-cv-protocol.md).
That study also completed on 2026-12-10: DINOv3 pooled OOF MAE **2.8154**, ImageNet
**3.0250**, with lower DINOv3 MAE in every fold and lower ImageNet 45+ macro MAE.
See the [verified full report](results/2026-12-10-convnext-lr-fivefold.md).
This is a separate standardized-head/low-LR family from the primary backbone
ranking. The [fixed 50/50 branch of stage 08A](results/2026-12-10-stage08a-fixed.md)
also completed: OOF MAE **2.7593**, a small 0.0562-year gain over DINOv3 whose
conditional CI crosses zero. Correlations, hard-selection oracle and subgroup/
disagreement audits are complete. The [two-model cross-fitted scalar branch](results/2026-12-10-stage08a-crossfit.md)
also completed: CF-MAE **2.7478**, CF-Composite **2.7516**. Both intervals versus
fixed 50/50 cross zero, with slightly worse macro/tail results. The
[secondary three-model simplex branch](results/2026-12-10-stage08a-three-model.md)
also completed: MAE **2.7188**, versus matched two-model step-0.05 **2.7475**;
the primary interval crosses zero. This completes the planned deployable 08A
branches under the server protocol. [Stage 08B](results/2026-12-10-stage08b-smart.md)
also completed six calibration/stacking/gating methods: logistic gate MAE
**2.7459**, with a small conditional improvement over fixed 50/50 but no new
method below the simplex's 2.7188 MAE. All 30 meta states replay and independent
refits match. [08C representation screening](representation-screen-protocol.md)
completed on 2026-12-11: one reused stretch control and three new sequential
fold-0 jobs, training seed 20260903. Dual-view MAE **2.5247** versus matched
letterbox-320 **2.6428**; the primary conditional interval crosses zero.
All 48 restored payloads, independent metrics/intervals and 148 historical
source checks pass; see the [full report](results/2026-12-11-representation-screen.md).
[08D grouped expert gating](results/2026-12-11-stage08d-gating.md) also completed:
sigmoid screening MAE **2.4935** versus learned constant **2.5127** and fixed
50/50 **2.4970**, with a primary conditional interval crossing zero. All 20
rules, 15 intervals and 62 new/parent payloads independently verify; no new
image training occurred. [Matched 08E five-fold continuation](results/2026-12-11-representation-fivefold.md)
also completed: dual-view OOF MAE **2.7528** versus matched letterbox **2.8728**,
with the primary conditional interval below zero. Fixed global+dual 50/50
reaches **2.6805**, improves the global control in every fold, and beats the
historical fixed gate in overall MAE. All eight new jobs, two fold-0 reuses,
141 restored payloads and 15 finished cloud runs verify. The 191 pre-training
tests and reuse audit passed. [08F cross-fitted fusion](results/2026-12-11-stage08f-fusion.md)
also completed: logistic MAE **2.6788** versus fixed **2.6805**, primary
conditional interval crossing zero. Piecewise has the lowest point estimate
**2.6703**, but its interval versus fixed also crosses zero. All 20 rules,
50 payloads and five finished cloud runs verify; the fixed blend remains
the reference. The [08G/08G.1 audit](results/2026-12-12-tail-legacy-audit.md)
now verifies collapse, all 25 guard decisions, and identical final/base tensors
in all five folds. Its collapse cause remains unestablished. The bounded
[matched continuation screen](results/2026-12-12-tail-screen.md) also completed:
two five-epoch fold-0 arms, neither with a safe + tail-qualified epoch.
Both return the unchanged base (fold-0 MAE 2.5247, 45+ macro MAE 6.3074).
All ten epoch decisions, 59 payloads and six cloud runs verify; private CAM
panels are fold-correct. No full five-fold specialist promotion was launched.
Multi-seed work remains deferred; these are not exact
historical-score replays or fully nested estimates.

1. Freeze source data and audit actual file hashes.
2. Recover CLEAN V2/V3, near-duplicate groups, historical split recipes, and
   validate the historical cohort counts. Freeze generated manifests.
3. Run a bounded GPU smoke check, then a development baseline with W&B from
   initialization, local artifacts, and remote checkpoint backup.
4. Follow the [complete backbone plan](backbone-study-plan.md), covering
   07A → 07A.1 → 07B: six frozen probes, six-model five-fold native-head
   comparison, a fold-0 screening summary from those same jobs, and the
   separate four-model controlled-head diagnostic. All initial experiments use
   only training seed 20260903; multi-seed is deferred to later fine-tuning
   robustness. Validate reuse of the completed EfficientNet baseline.
   This extends the old
   three-finalist confirmation; original notebook hyperparameters and shortlist
   are not mandatory defaults for the harmonized server comparison.
5. Fixed 50/50/complementarity, two-model scalar cross-fitting, the secondary
   three-model simplex and 08B calibration/stacking/gating are complete.
   08C representation screening is complete as a separate single-fold family.
   08D age-dependent versus constant cross-fitted expert mixing is complete;
   its extra gain over fixed mixing is small and uncertain.
   08E is complete under its matched single/dual five-fold protocol, including
   fixed fusion and the historical fixed gate. 08F cross-fitted fusion is
   complete, with small uncertain gains versus fixed global+dual. The 08G/08G.1
   audit and bounded 08G.1 matched continuation are complete; both continuations
   fall back to base. These settings are not promoted to full specialist CV.
6. Remaining mechanism ablations require separate questions and matched
   controls. Do not run all historical training by default.

**Next bounded family, 2026-12-12:** the
[source-only cross-site screen](cross-site-screen-protocol.md) asks whether
the selected dual-view architecture transfers between FKG UB and IIUM.
Two new source-only jobs start from original external pretrained weights,
not mixed-site fine-tuned weights. Source fold-0 MAE alone selects each
checkpoint; the opposite institution's fold-0 rows are scored afterwards.
The source-training median and common-bin reports expose age-prior/support
differences. This is a new, separately controlled Notebook-03-inspired family;
not the old six-view suite or a pristine external test. One seed only.
The [completed screen](results/2026-12-12-cross-site-screen.md) has FKG-only
source MAE 2.2762 / IIUM target MAE 4.8875. The IIUM-only model is nearly
constant already on source validation (prediction SD 0.00218); its FKG target
MAE 9.7021 does not establish learned transfer performance. All 26 epoch
reconstructions, 41 restored payloads and four finished runs verify; 277
pre-launch tests passed. The subsequent
[saved-checkpoint audit](results/2026-12-12-cross-site-collapse-audit.md)
also completed: FP32 preserves near-collapse, with variation already shrinking
in the late backbone on 12 hash-selected IIUM training images. Source-age
buffers/AdamW counters match; bounded gradients remain connected. All 282
pre-audit tests, 1,620 predictions, 192 matrices and ten new restored numeric
payloads verify. No model-state change or optimizer update occurred. A
separately frozen source-only IIUM optimization intervention is the next
question. Following authorization, the
[single-factor IIUM intervention](results/2026-12-12-iium-lr-repair.md)
completed: backbone LR 3e-5 → 3e-6, original pretrained restart, saved failed
control, same trainer/seed/source-only data and selection. Selected epoch 20
has source MAE **3.1835** (control 10.2570), prediction SD **12.4755** and FKG
target MAE **5.2965** (control 9.7021). Both registered source-recovery guards
pass; target underestimation and older-age errors persist. All 296 pre-run
tests, A100 preflight, 20 independent epoch reconstructions and 37 restored
payloads/four finished runs verify.

**Completed family, 2026-12-12:** the separately frozen
[Stage 04 photometric style screen](results/2026-12-12-style-screen.md) reuses this
viable IIUM control and trains exactly one new IIUM → FKG arm, seed 20260903.
Only the brightness/contrast/gamma package changes; dual-view geometry,
low LR, source-only fitting and source-MAE checkpoint selection stay fixed.
Selected epoch 14 after 19 completed epochs: source MAE **3.0714**; primary
FKG target macro MAE **6.3763 → 5.6879**, difference −0.6883, conditional
group interval [−1.0880,−0.2414]. Target overall MAE improves **5.2965 →
4.6316**, with residual older-age errors and underestimation. All 311 tests,
A100 preflight, 19 independent epoch reconstructions and **38 restored
payloads / four finished runs** verify. Both source-difference intervals
cross zero. This remains a single-seed exploratory result on previously
evaluated development data; training/selection uncertainty is excluded.
No additional seed, full CV, historical holdout or CORAL/DANN was launched
by that stage.

**Completed family, 2026-12-12; published 2026-12-13:** the
[intensity normalization screen](results/2026-12-12-normalization-screen.md)
trains exactly one new IIUM → FKG model, seed 20260903, with per-original-image
percentile 1–99% + CLAHE at train/evaluation. Raw dental crop coordinates,
baseline stochastic augmentation, low learning rates, split and source-only
selection remain matched. Source selects epoch 10 after 15 completed epochs.
Primary target macro MAE improves **6.3763 → 5.1722**, difference −1.2041,
conditional group interval [−1.8007,−0.5961]; target MAE **4.0152**. Source
MAE worsens **3.1835 → 3.5013**, difference interval [+0.0827,+0.5301].
Target macro MAE versus style has an interval crossing zero. All 336 tests,
A100 preflight, independent 15-epoch/eight-interval reconstruction and **53
restored payloads / five finished runs** verify. Retain all three models
and the source/target tradeoff; no automatic promotion, style combination,
target adaptation, extra seed, full CV, CORAL/DANN or later suite is launched.

See `experiment-ledger.md` for what actually ran on this server.

**Next authorized branch, 2026-12-13:** the bounded
[CORAL UDA protocol](coral-screen-protocol.md) adds label-free covariance
alignment to the completed style recipe. One IIUM → FKG job, original
pretrained restart, seed20260903. Supervised source1074/validation270 are
unchanged; FKG folds1–4 provide308 unlabeled adaptation images, disjoint from
75 fold0 evaluation images and both source partitions. Style8hxdeato is the
primary control; rawvvse0sii is secondary. Source MAE still selects checkpoints;
primary endpoint is post-selection target macro-MAE difference versus style.
Technical zero-weight equivalence must pass before reusing the control.
Preflight/scientific launch are pending; no CORAL result is claimed here.

**CORAL background launch, 2026-12-13:** [launch report](results/2026-12-13-coral-screen-launch.md), [W&B vep5ww91](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/vep5ww91), clean `44a8364`. All 358 tests and restored zero-weight-equivalence preflight pass. First epoch source MAE 5.9422, 62 updates/6 AMP skips; 540 target exposures cover 308 label-free adaptation images. First cloud checkpoint verified, target-evaluation predictions absent. One detached job/max 20 epochs/patience 5; final transfer comparisons pending. Source selection, no evaluation-target training, extra seed/full CV or historical holdout.
