# Stage 04 intensity normalization — completed

**Normalization improves the registered FKG target macro MAE from 6.3763
to 5.1722 years against raw control.** The difference is **−1.2041 years**,
conditional paired-group 95% interval **[−1.8007, −0.5961]**. Target overall
MAE falls **5.2965 → 4.0152**. Source MAE increases **3.1835 → 3.5013**,
with its conditional difference interval wholly above zero.

This is a source/target tradeoff. Against the saved style model, normalization
has lower target overall MAE, but the target macro-MAE difference interval
crosses zero. It does not establish uniform superiority over style or better
dual-site performance. All three model records are retained.

Completed **2026-12-12, 19:40:08 UTC**; publication and cloud/hash recheck
**2026-12-13**. One scientific job, seed **20260903**, with raw/style controls
reused unchanged.

**[Frozen protocol](../normalization-screen-protocol.md) ·
[Launch witness](2026-12-12-normalization-screen-launch.md) ·
[Independent proof](normalization-screen-verification.json) ·
[W&B summary uok31fwh](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/uok31fwh) ·
[Model e4sudiaz](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e4sudiaz)**

![Source learning and target age-bin errors](../assets/normalization-screen.svg)

## Selected-checkpoint comparison

Train on **1,074 IIUM folds 1–4** images. MAE on **270 IIUM fold-0** rows alone
selects epoch **10**; training stops at **15** after five non-improving epochs.
Only then score the same previously evaluated **75 FKG UB fold-0** development
images. Raw selected epoch 20/20; style selected 14/19 under the same rule.

| Measure | Raw control | Style reference | Normalized | Registered role vs raw |
| :-- | --: | --: | --: | :-- |
| FKG target macro MAE | 6.3763 | 5.6879 | **5.1722** | Primary |
| FKG target overall MAE | 5.2965 | 4.6316 | **4.0152** | Secondary |
| IIUM source MAE | 3.1835 | **3.0714** | 3.5013 | Secondary |
| IIUM source macro MAE | 3.9845 | **3.7586** | 4.5346 | Secondary |

Errors are years. Macro MAE averages observed age bins equally: five bins on
FKG, six on IIUM. FKG has no 60+ cases. On the common five-bin source subset
(262 rows), normalized MAE is **3.2984**, macro MAE **3.4120**; both are also
higher than raw (3.0179/3.0599) and style (2.9192/2.8994). Source deterioration
is not solely a consequence of including the eight IIUM 60+ rows.

| Measure | Source raw / style / normalized | Target raw / style / normalized |
| :-- | :-- | :-- |
| RMSE | 4.6631 / 4.3836 / 4.9937 | 7.5899 / 6.7759 / 6.1732 |
| R² | 0.8800 / 0.8939 / 0.8623 | 0.6886 / 0.7518 / 0.7940 |
| Bias, prediction − age | −0.6833 / −0.4762 / −1.0310 | −4.2754 / −3.4382 / **−2.2802** |
| Prediction SD | 12.4755 / 12.4556 / 12.4502 | 9.6026 / 10.3879 / 10.6494 |
| Within 1 year | 30.74% / 25.93% / 21.85% | 13.33% / 18.67% / 26.67% |
| Within 2 years | 49.63% / 50.00% / 44.44% | 33.33% / 40.00% / 38.67% |
| Within 5 years | 80.37% / 79.63% / 77.78% | 64.00% / 73.33% / 78.67% |
| 45+ macro MAE | 7.8059 / 7.1413 / 8.7692 | 13.8801 / 12.5822 / **11.8418** |
| Historical 30+ macro MAE | 6.7107 / 6.1205 / 7.3793 | 12.7274 / 11.4088 / 10.0006 |

Source prediction SD remains **9.5979–14.1070 years** across all 15 epochs;
no near-constant source-output epoch is observed. Both descriptive source
health guards pass: selected SD ≥1 year and MAE gain **6.8131 years** against
the source-training median predictor (MAE 10.3144). These guards do not
establish improvement over the learned controls, select checkpoints or
authorize further training.

## Predeclared paired uncertainty

Normalized minus reference; negative means lower normalized error. Only
target macro MAE versus raw is primary. All style comparisons are secondary.

| Population / metric | Reference | Difference | Conditional 95% group interval | Role |
| :-- | :-- | --: | :-- | :-- |
| FKG macro MAE | Raw | **−1.2041** | **[−1.8007, −0.5961]** | Primary |
| FKG overall MAE | Raw | −1.2813 | [−1.7665, −0.8034] | Secondary |
| IIUM overall MAE | Raw | **+0.3178** | **[+0.0827, +0.5301]** | Secondary |
| IIUM macro MAE | Raw | +0.5501 | [+0.1773, +0.8920] | Secondary |
| FKG macro MAE | Style | −0.5158 | **[−1.0718, +0.0340]** | Secondary |
| FKG overall MAE | Style | −0.6164 | [−1.0683, −0.1877] | Secondary |
| IIUM overall MAE | Style | +0.4300 | [+0.2045, +0.6502] | Secondary |
| IIUM macro MAE | Style | +0.7760 | [+0.3223, +1.2513] | Secondary |

Whole-group bootstrap: **1,000 draws**, seed 20260903, **75 FKG groups** and
**266 IIUM validation groups**, preserving paired rows. All overall-MAE draws
are valid; macro retains **998/1,000** draws per population/reference with
all observed bins represented, exceeding the registered ≥950 threshold.

The primary interval supports improvement against raw under this conditional
comparison. The style macro interval crosses zero; it is not evidence of
equivalence. The four source intervals lie above zero, documenting source
degradation. Intervals condition on fitted, validation-selected checkpoints;
they omit training-seed, checkpoint/pipeline selection and adaptive research
history uncertainty. Secondary intervals are unadjusted for multiplicity.

## Target age-bin behavior

| FKG age bin | N | Raw MAE | Style MAE | Normalized MAE |
| :-- | --: | --: | --: | --: |
| 0–10 | 15 | 1.9830 | 1.9266 | **2.1620** |
| 10–18 | 6 | 0.7189 | 0.6643 | **1.4804** |
| 18–30 | 36 | 3.7247 | 3.0314 | 2.2172 |
| 30–45 | 9 | 11.5748 | 10.2353 | **8.1593** |
| 45–60 | 9 | 13.8801 | 12.5822 | **11.8418** |

Normalization improves target point MAE in the three adult bins and worsens
both younger bins. The 30–45 group now beats its source-median predictor
(MAE 10.2222), but older-age errors remain large. Groups of six/nine cases
do not support broad subgroup claims. Lower aggregate target error does
not demonstrate scanner-invariant features or clinical reliability.

## Intervention and provenance

The single changed factor is per-original-image grayscale RGB, percentile
1–99 scaling and CLAHE (clip 2.0/grid 8×8). Apply once to the whole original
before both views, using raw-derived crop coordinates and unchanged padding.
Keep baseline affine/autocontrast RNG, view synchronization and ImageNet
tensor normalization intact. Each scored image supplies its own percentiles
at inference; no pooled target statistics, target labels or target images
enter fitting. No style+normalization combination was trained.

All other scientific controls match raw: original external pretrained DINOv3
ConvNeXt-Tiny restart, zero standardized head, source mean 29.4102/sample SD
14.0297, dual 320×640 views, Huber δ5/source SD², uniform sampling, AdamW
backbone LR **3e-6** / head **2e-4**, batch 16, AMP, cosine floor 1e-6, seed
**20260903** and frozen split/selection rules. Clean scientific Git
**`1d30412`**; manifest/source/pretrained checksums are in the public proof
and private model bundle. The preprocessing components were not separately
ablated; comparisons with style do not establish their interaction.

The project adds only opencv-python-headless **4.8.1.78** (runtime 4.8.1),
with existing NumPy **1.24.1** and shared packages unchanged. One OpenCV
thread, OpenCL disabled; runtime/build digest is pinned and recorded in
model environment provenance. Notebook 04 instead used EfficientNet-B0,
a different split, single 256×512 input and different optimization budget.
Its normalization arithmetic is preserved under the explicitly different
harmonized dual-view recipe; exact Kaggle score replay is not claimed.

## Completion and verification

Controller **19:04:00 → 19:40:08 UTC, 2026-12-12**, **36 min 08 s** end to end;
completion **02:40:08 WIB, 2026-12-13**. Fifteen epochs, **1,014 real optimizer
updates / six AMP skips**, all skips in epoch 1. The detached worker and
controller have exited normally; no further training was launched.

All **336 pre-execution tests**, including 25 normalization-specific cases,
and the A100 batch-2/16 preflight pass. The 12-image IIUM training audit
verifies exact historical pixels, raw crop preservation, unchanged baseline
RNG, finite changed tensors and deterministic normalized evaluation. Batch-16
preflight peak is **8.08 GiB**; technical weights are discarded.

The independent CPU verifier reconstructs all 15 epochs, selection/stopping,
source-only statistics, manifests, source bytes, schedules, optimizer counters,
finite best/last weights, metrics/subgroups and all eight paired intervals.
Source checkpoint replay agrees within 1e-6 years; serialized target replay
is bitwise identical. Selection froze at **19:37:36 UTC**; target inference
started at **19:37:59 UTC**. Best-checkpoint SHA stays unchanged across scoring.

| Direct cloud bundle | Run | Restored payloads |
| :-- | :-- | --: |
| Normalization technical preflight | yva10sf2 | 4 |
| Reused raw model | vvse0sii | 15 |
| Reused style model | 8hxdeato | 15 |
| New normalized model | e4sudiaz | 15 |
| New comparative summary | uok31fwh | 4 |
| **Total** | **Five finished cloud runs** | **53** |

All 53 local/restored payloads were rehashed and all five cloud states
rechecked on 2026-12-13. The [public proof](normalization-screen-verification.json)
is a byte-for-byte copy of the completed automatic verification. The
[plot source](../../scripts/plot_normalization_screen.py) reads checksummed
aggregate histories/subgroups only. Outputs: `runs/stage04-normalization-v1/`;
restored bundles: `artifacts/restored/`. No radiographs were uploaded or
patient-level records published to Git.

This remains a single-seed exploratory result on previously evaluated
development cohorts. Cross-site scores stay separate from mixed-site OOF;
the fixed global+dual OOF reference remains **2.6805**. No historical holdout,
new seed, full CV, CORAL/DANN, target adaptation or automatic method promotion
occurred. The source/target tradeoff remains part of any separately specified
follow-up.
