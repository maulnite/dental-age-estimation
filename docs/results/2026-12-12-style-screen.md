# Stage 04 photometric style screen — completed

**The registered primary target macro MAE improves from 6.3763 to 5.6879
years.** Style minus control is **−0.6883 years**, conditional paired-group
95% interval **[−1.0880, −0.2414]**. Target overall MAE improves from **5.2965
to 4.6316 years** on the same previously evaluated 75-image FKG UB subset.
Underestimation and older-age errors remain substantial.

Only the training brightness/contrast/gamma package changes. The saved
viable IIUM control, seed **20260903**, data, low learning rates, initialization,
geometry and source-only checkpoint selection remain matched. This supports
a benefit for this package under this recipe and development cohort; it does
not establish which component helps or a universal domain-robustness result.

**[Frozen protocol](../style-screen-protocol.md) ·
[Launch witness](2026-12-12-style-screen-launch.md) ·
[Independent proof](style-screen-verification.json) ·
[W&B summary 5293j7yo](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/5293j7yo) ·
[Model 8hxdeato](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/8hxdeato)**

![Source learning and target age-bin errors](../assets/style-screen.svg)

## Selected-checkpoint results

Train on **1,074 IIUM folds 1–4** images; source-validation MAE on **270 IIUM
fold-0** images alone selects epoch **14**. Training stops at epoch **19**
after five non-improving epochs. Only after immutable checkpoint selection
is the same **75 FKG UB fold-0** target subset scored. Control vvse0sii was
selected at epoch 20 after 20 epochs under the same selection rule.

| Measure | Saved control | Style | Role |
| :-- | --: | --: | :-- |
| FKG target macro MAE | 6.3763 | **5.6879** | Primary |
| FKG target overall MAE | 5.2965 | **4.6316** | Secondary |
| IIUM source MAE | 3.1835 | **3.0714** | Secondary |
| IIUM source macro MAE | 3.9845 | **3.7586** | Secondary |

Values are years. Macro MAE gives equal weight to observed age bins. FKG has
five observed bins and no 60+ cases; IIUM has six. On the common five-bin
support, IIUM has 262 rows: style MAE **2.9192** vs control 3.0179, macro MAE
**2.8994** vs 3.0599. Cross-site results are a separate family from mixed-site
five-fold OOF; they do not update the fixed-blend OOF reference of 2.6805.

| Selected model measure | IIUM control | IIUM style | FKG control | FKG style |
| :-- | --: | --: | --: | --: |
| RMSE | 4.6631 | 4.3836 | 7.5899 | 6.7759 |
| R² | 0.8800 | 0.8939 | 0.6886 | 0.7518 |
| Bias, prediction − age | −0.6833 | −0.4762 | −4.2754 | **−3.4382** |
| Prediction SD | 12.4755 | 12.4556 | 9.6026 | 10.3879 |
| Within 1 year | 30.74% | 25.93% | 13.33% | 18.67% |
| Within 2 years | 49.63% | 50.00% | 33.33% | 40.00% |
| Within 5 years | 80.37% | 79.63% | 64.00% | 73.33% |
| 45+ macro MAE | 7.8059 | 7.1413 | 13.8801 | **12.5822** |
| Historical 30+ macro MAE | 6.7107 | 6.1205 | 12.7274 | 11.4088 |

Source within-1-year and within-5-year rates fall despite the lower source
MAE; improvement is not uniform across metrics. Source prediction SD stays
between **9.5281 and 14.1454 years** across all 19 epochs. Both descriptive
source-health guards remain satisfied: selected SD ≥1 year and MAE gain
**7.2431 years** over the source-training median predictor (MAE 10.3144).
Those guards neither select checkpoints nor promote further experiments.

## Paired uncertainty

| Population / metric | Style − control | Conditional 95% group interval | Valid draws | Role |
| :-- | --: | :-- | --: | :-- |
| FKG macro MAE | **−0.6883** | **[−1.0880, −0.2414]** | 998/1,000 | Primary |
| FKG overall MAE | −0.6649 | [−0.9599, −0.3845] | 1,000/1,000 | Secondary |
| IIUM overall MAE | −0.1122 | [−0.2855, +0.0559] | 1,000/1,000 | Secondary |
| IIUM macro MAE | −0.2259 | [−0.6028, +0.1078] | 998/1,000 | Secondary |

Bootstrap resamples whole near-duplicate groups with replacement, preserving
pairing: **75 target groups**, **266 source-validation groups**, seed 20260903.
Macro draws must contain every observed bin and exceed the registered 950
valid-draw minimum. Both target intervals lie below zero; both source
intervals cross zero. These intervals condition on selected checkpoints;
they omit training-seed, checkpoint-selection and adaptive research-history
uncertainty. Secondary comparisons have no multiplicity correction.

## Target age-bin errors

| FKG age bin | N | Control MAE | Style MAE |
| :-- | --: | --: | --: |
| 0–10 | 15 | 1.9830 | 1.9266 |
| 10–18 | 6 | 0.7189 | 0.6643 |
| 18–30 | 36 | 3.7247 | 3.0314 |
| 30–45 | 9 | 11.5748 | **10.2353** |
| 45–60 | 9 | 13.8801 | **12.5822** |

Every observed target bin has a lower point MAE, but the older groups are
small and still have large errors. In the 30–45 bin, style's 10.2353 MAE
remains slightly worse than the source-median predictor's 10.2222. These
subgroup observations do not establish clinical utility or transportability
to a new institution, scanner or age distribution.

## Matched intervention and historical deviations

The package uses brightness [0.75,1.25], contrast [0.70,1.30] in random order,
then gamma [0.75,1.30] with probability 0.60. Epoch/sample-local parameters
are shared between views without consuming global RNG. Baseline affine,
autocontrast and their draws remain intact; evaluation is unchanged.

Both arms restart from the same original external pretrained DINOv3
ConvNeXt-Tiny, zero standardized head, dual views 320×640, source-only mean
29.4102/sample SD 14.0297, Huber δ5/source SD², AdamW backbone LR **3e-6** /
head **2e-4**, batch 16, AMP and cosine floor 1e-6. A config guard permits
only the augmentation package; tests verify AST-identical scientific
training/export functions. Initialization fingerprint and data manifest match
the control. No target images or statistics enter training or normalization.

Notebook 04 instead used EfficientNet-B0, 256×512, a different split and
stronger geometry/autocontrast with its style recipe. This arm isolates its
photometric components under harmonized controls, with explicitly different
PIL/torchvision gamma and local RNG. It does not claim exact Kaggle numerical
reproduction. Components have not been individually ablated.

## Execution, artifacts and verification

Controller **18:02:20 → 18:35:58 UTC, 2026-12-12**: **33 min 38 s** end to end
(completion **01:35:58 WIB, 2026-12-13**). One seed/job; clean scientific Git
**`7e54789`**, 19 epochs, **1,286 real optimizer updates / six AMP skips**, all
skips in epoch 1. Training and controller have exited; no GPU job remains.

All **311 pre-execution tests** and the A100 batch-2/16 preflight pass. The
12-image training-only tensor audit verifies identity/evaluation equivalence,
preserved baseline RNG and finite changed style tensors. Batch-16 preflight
peak is 8.08 GiB; technical weights are discarded. Scientific training uses
four CPU threads, two workers and a 20% GPU allocator cap.

Independent CPU reconstruction checks all 19 epochs and source-only selection,
source statistics, split identity, source hashes, schedules, optimizer counters,
finite best/last checkpoints, selected predictions, subgroup metrics and all
four paired intervals. Source checkpoint replay agrees within 1e-6 years;
serialized target inference is bitwise identical. Selection was frozen at
**18:34:02 UTC**; target inference began at **18:34:18 UTC**. Best checkpoint
hash remains unchanged across target scoring.

| Cloud bundle | Run | Restored payloads |
| :-- | :-- | --: |
| Style technical preflight | 0wkhnc18 | 4 |
| Reused viable control | vvse0sii | 15 |
| New style model | 8hxdeato | 15 |
| New comparative summary | 5293j7yo | 4 |
| **Total** | **Four finished cloud runs** | **38** |

All 38 local/restored payloads were rehashed and all four cloud states
rechecked before publication. [Public proof](style-screen-verification.json)
is a byte-for-byte copy of the completed automatic verification. Local
outputs: `runs/stage04-style-v1/`; restored bundles: `artifacts/restored/`.
The [plot source](../../scripts/plot_style_screen.py) reads checksummed
aggregate histories/subgroups only.

This is an exploratory, single-seed development result on a target already
used in earlier stages. The historical 288-image holdout remains excluded.
No radiographs were uploaded; public Git contains aggregates only. No
additional seed, full CV, normalization, CORAL/DANN or later training suite
was launched. Any further method needs a separately specified matched control.
