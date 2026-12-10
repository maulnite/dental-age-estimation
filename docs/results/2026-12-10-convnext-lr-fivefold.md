# Matched low-LR ConvNeXt five-fold results

**Completed 2026-12-10 at 09:01:48 UTC.** Eight new jobs finished; both
verified fold-0 runs were reused unchanged. DINOv3 ConvNeXt achieves pooled
OOF MAE **2.8154 years**, compared with **3.0250** for ImageNet ConvNeXt under
the same low-LR recipe. DINOv3 has lower MAE in all five folds. ImageNet has
lower error on the 45+ macro metric, so the advantage is not uniform across ages.

**[W&B final summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ibxdjuez) · [Frozen protocol](../convnext-lr-cv-protocol.md) · [Aggregate verification](convnext-lr-cv-verification.json) · [Launch record](2026-12-10-convnext-lr-fivefold-launch.md)**

![Complete matched low-LR OOF results](../assets/convnext-lr-fivefold.svg)

## Pooled development OOF

Both models cover exactly **1,727 development images**, using the same frozen
grouped five folds and training seed **20260903**. The recipe keeps backbone
LR **3e-5**, head LR **2e-4**, the standardized head/target bundle, input/cache,
augmentation, loss, batch and stopping rules fixed. The intended factor is
backbone/pretraining identity, including the recorded timm/torchvision adapters.

| Metric | DINOv3 ConvNeXt | ImageNet ConvNeXt |
| :-- | --: | --: |
| **MAE, years** | **2.8154** | **3.0250** |
| RMSE, years | 4.2761 | 4.3365 |
| R² | 0.9087 | 0.9061 |
| Bias, prediction − target | −0.2627 | −0.0881 |
| Macro age-bin MAE | 3.7107 | 3.7119 |
| 45+ macro MAE | 7.0195 | **6.5670** |
| Historical 30+ macro MAE | 5.9054 | 5.7095 |
| Within ±1 year | 32.72% | 27.33% |
| Within ±2 years | 53.33% | 49.68% |
| Within ±5 years | 83.03% | 80.78% |
| Training-only median dummy MAE | 10.6651 | 10.6651 |

The pooled MAE difference **ImageNet − DINOv3 = +0.2096 years** has a
conditional 95% group-bootstrap interval **[+0.1132, +0.3202]**. The predeclared
1,000 draws resample 1,708 historical near-duplicate candidate groups, keeping
their rows together. These intervals condition on the fitted predictions;
they do not include training-seed variance or recipe-selection uncertainty.

## All five folds retained

| Fold | Validation n | DINOv3 MAE | Best / completed epoch | ImageNet MAE | Best / completed epoch |
| :-- | --: | --: | :-- | --: | :-- |
| 0, reused | 345 | 2.5871 | 18 / 20 | 3.0140 | 13 / 18 |
| 1 | 348 | 3.0052 | 17 / 20 | 3.1469 | 9 / 14 |
| 2 | 343 | 2.7416 | 20 / 20 | 2.9616 | 17 / 20 |
| 3 | 346 | 2.7273 | 15 / 20 | 2.8929 | 20 / 20 |
| 4 | 345 | 3.0141 | 14 / 19 | 3.1086 | 20 / 20 |

DINOv3 predictions remain variable across every saved epoch validation
evaluation in all five folds: minimum prediction std **8.0346 years**, minimum
**317** unique predictions in an evaluated fold. Its 99 total epochs contain
8,590 real optimizer updates and 23 AMP skips. ImageNet's 92 epochs contain
7,996 updates and eight skips; its minimum prediction std is 11.2542 years.
No constant-output failure was observed in either model's saved epoch results.
This is not a new layer-level feature audit or evidence about other seeds.

DINOv3's fold MAE sample std is 0.1876 years; ImageNet's is 0.1042. Variation
between these fixed folds is not training-seed robustness.

## Age and source tradeoffs

DINOv3 has lower MAE in both mixed-training source subgroups: FKG UB
**2.5336 vs 2.7689** (383 images), and IIUM **2.8958 vs 3.0980** (1,344 images).
These are subgroup results under mixed-site training, not a cross-site transfer
test.

At ages 60+, ImageNet is better: MAE **8.0038 vs 8.9645 years** across 58
images. Both underpredict this group, with bias −7.4346 and −8.8062 years,
respectively. At ages 45–60, DINOv3 is slightly better (5.0745 vs 5.1301),
but its larger 60+ error raises the 45+ macro average. Macro age-bin MAE is
almost equal despite the difference in pooled MAE; the cohort's age imbalance
must remain visible in model selection.

Residual correlation is **0.8286**; absolute-error correlation is **0.7634**.
These descriptive results motivate checking complementarity, but do not
establish that an ensemble will outperform DINOv3. No blend has been scored
or selected by this study.

## Provenance and independent verification

The queue ran **07:49:30 → 09:01:48 UTC**, about **1 h 12 min 18 s**, including
model uploads, downloads and integrity checks. The controller exited normally;
no project GPU training process remains. Other users' GPU processes were
preserved. The original trainer and all frozen experiment sources are unchanged.

Independent verification confirmed:

- All ten fold configs, clean training provenance, source/environment/input
  guards, training-only target statistics, exact membership and labels,
  checkpoint selection, two-group cosine schedules and early stopping.
- Numeric MAE/RMSE independently recomputed with NumPy; both full OOF arrays
  equal the reassembled fold predictions in frozen manifest order. Each covers
  all 1,727 IDs exactly once, with zero group/fold overlap.
- **13 restored bundles / 126 payload SHA-256 values match**: ten model bundles
  (including two reused), two OOF bundles and one final comparison. All 13
  corresponding remote W&B runs are `finished`.
- **128 historical Git source checks** match recorded digests. Both pretrained
  files were rehashed. The final metrics, paired bootstrap and correlation
  tables were independently recomputed and match.

The 84-test suite passed before launch, including a complete synthetic OOF
publication check. No scientific implementation changed afterward. Patient-level
data, predictions and checkpoints remain outside Git; no radiographs were
uploaded. The historical holdout was excluded from scoring.

| Model OOF | W&B run |
| :-- | :-- |
| DINOv3 | [2vgl5vg8](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/2vgl5vg8) |
| ImageNet | [ilwsxgzq](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ilwsxgzq) |
| Final comparison | [ibxdjuez](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ibxdjuez) |

Local outputs are under `runs/convnext-lr-fivefold-v1/`: per-job directories,
`aggregates/<model>/` for OOF predictions/metrics/fold summaries/lineage, and
`aggregate/` for the comparison, bootstrap, correlations and combined aligned
OOF data. Downloaded copies are in `artifacts/restored/<run-id>/`. The committed
verification JSON contains only aggregate evidence and artifact identities.

## Scope and next step

The result supports DINOv3's lower pooled MAE **within this low-LR family**.
The earlier native-head/common-LR six-model ranking remains a separate result:
its ImageNet ConvNeXt MAE is 2.8927, with a different head/target/LR recipe.
Comparing that score with 2.8154 describes different recipes; it does not isolate
the effect of pretraining or backbone LR. Standardized-head equal-LR controls
were run only on fold 0, not all five folds.

This continuation follows development exploration, including the earlier
fold-0 recipe decision. Validation labels select checkpoints, and the five
folds share one training seed. These remain development estimates, not an
independent confirmatory test or evidence of seed robustness.

The next planned stage is **08A**: a separately frozen complementarity analysis
and fixed 50/50 blend of the two aligned low-LR OOF inputs. No stage-08 blend,
learned fusion, extra training seed or additional model fitting was launched
by this controller.

**Subsequent fixed analysis:** the [stage 08A fixed branch](2026-12-10-stage08a-fixed.md)
completed separately with blend MAE 2.7593 and a small primary gain whose
conditional CI crosses zero. The base OOF artifacts and this comparison
remain unchanged.
