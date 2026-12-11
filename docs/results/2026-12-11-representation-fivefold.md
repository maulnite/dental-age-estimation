# Stage 08E · matched five-fold representation and fixed fusion

**Completed and independently verified, 2026-12-11 at 15:38:04 UTC.** Eight new jobs and two unchanged 08C fold-0 reuses cover all **1,727 development images / 1,708 near-duplicate groups**. The detached queue took approximately **4 hours 24 minutes**, including training, cloud backup/restoration, aggregation and independent verification. Every new job completed 20 epochs. Training seed is **20260903** throughout.

**Main finding:** dual-view improves the matched letterbox control by **0.1200 years** in pooled MAE; the predeclared primary conditional grouped interval excludes zero. The fixed **50% global ConvNeXt + 50% dual-view** blend has the lowest MAE in this stage, **2.6805 years**, and improves the global control in every fold. The historical fixed sigmoid does not improve global MAE and is worse than the fixed blend.

[Frozen protocol](../representation-cv-protocol.md) · [Specification](../../configs/representation-cv.yaml) · [Launch record](2026-12-11-representation-cv-launch.md) · [Verification proof](representation-cv-verification.json) · [W&B summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/1eu04w0t)

![Five-fold representation results and conditional comparison intervals](../assets/representation-fivefold.svg)

## All predeclared OOF methods

All methods use the same development membership and frozen folds. Global ConvNeXt is the existing 50/50 blend of low-LR DINOv3 stretch and ImageNet ConvNeXt. Dual-view adds the frozen anatomical crop with a shared backbone and feature-fusion head; letterbox uses the same 320 × 640 global view. No fusion parameter is fitted here.

| Method | MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: |
| DINOv3 stretch 256 | 2.8154 | 4.2761 | 3.7107 | 7.0195 |
| DINOv3 letterbox 320 | 2.8728 | 4.4030 | 3.7456 | 7.1243 |
| DINOv3 dual-view 320 | 2.7528 | 4.0429 | 3.4911 | 6.5093 |
| Global ConvNeXt 50/50 | 2.7593 | 4.1171 | 3.5520 | 6.6129 |
| Stretch + dual 50/50 | 2.7092 | 4.0352 | 3.5317 | 6.7050 |
| Global + dual 50/50 | 2.6805 | 3.9696 | 3.4501 | 6.4879 |
| Historical fixed sigmoid | 2.7602 | 4.1056 | 3.4972 | 6.4513 |

The 2.6805 blend has R² **0.9213**, bias **−0.2431 years**, within-two-year accuracy **56.28%**, and within-five-year accuracy **84.31%**. It lowers MAE, RMSE and age-bin macro MAE versus either constituent. The fixed historical gate has slightly lower 45+ macro MAE within this stage, but higher overall MAE. These are separate objectives; no tail-optimized winner was selected.

The earlier three-model simplex reached **2.7188** on the same development cohort. The new fixed blend is **0.0382 years lower as a point estimate**. That cross-family comparison was not one of the nine predeclared paired tests in this stage, so this is context rather than a new confirmatory comparison.

## Paired conditional comparisons

Negative differences favor the candidate. Intervals use 1,000 paired resamples of 1,708 near-duplicate groups, conditioning on the fitted prediction vectors. Only dual minus letterbox is primary; secondary intervals are unadjusted.

| Candidate − reference | Δ MAE | Conditional 95% CI | Role |
| :-- | --: | :-- | :-- |
| DINOv3 dual-view 320 − DINOv3 letterbox 320 | -0.1200 | [-0.2094, -0.0372] | primary |
| DINOv3 dual-view 320 − DINOv3 stretch 256 | -0.0627 | [-0.1554, +0.0254] | secondary |
| DINOv3 letterbox 320 − DINOv3 stretch 256 | +0.0573 | [-0.0135, +0.1341] | secondary |
| Stretch + dual 50/50 − DINOv3 stretch 256 | -0.1063 | [-0.1536, -0.0592] | secondary |
| Stretch + dual 50/50 − DINOv3 dual-view 320 | -0.0436 | [-0.0871, +0.0024] | secondary |
| Global + dual 50/50 − Global ConvNeXt 50/50 | -0.0787 | [-0.1203, -0.0363] | secondary |
| Global + dual 50/50 − DINOv3 dual-view 320 | -0.0722 | [-0.1127, -0.0304] | secondary |
| Historical fixed sigmoid − Global ConvNeXt 50/50 | +0.0009 | [-0.0372, +0.0395] | secondary |
| Historical fixed sigmoid − Global + dual 50/50 | +0.0796 | [+0.0408, +0.1205] | secondary |

Dual-view has lower MAE than letterbox in **four of five folds**; fold 3 worsens slightly. Its difference from stretch has an interval crossing zero. The global+dual blend improves both global and dual pooled MAE, with secondary conditional intervals below zero. The historical gate uses the externally frozen threshold **45**, temperature **2**, maximum dual weight **1** and prediction-mean proxy, not the 08D screening-selected rule.

## Fold and institution checks

| Fold | Letterbox MAE | Dual-view MAE | Global MAE | Global+dual MAE |
| --: | --: | --: | --: | --: |
| 0 | 2.6428 | 2.5247 | 2.6851 | 2.5337 |
| 1 | 3.2198 | 2.9104 | 2.8842 | 2.7865 |
| 2 | 2.8450 | 2.7316 | 2.6596 | 2.6286 |
| 3 | 2.6896 | 2.6950 | 2.6311 | 2.6157 |
| 4 | 2.9639 | 2.9007 | 2.9349 | 2.8371 |

| Institution | n | Letterbox MAE | Dual-view MAE | Global+dual MAE |
| :-- | --: | --: | --: | --: |
| FKG UB | 383 | 2.5400 | 2.4490 | 2.4138 |
| IIUM | 1344 | 2.9676 | 2.8393 | 2.7565 |

Both institutional point estimates improve for the fixed blend versus the global control. These within-development subgroup results do not establish cross-site transportability. Full age-bin/site tables, correlations and prediction vectors remain in the private numeric artifact.

## Completed training lineage

| Variant | Fold | Run | Best / completed epoch | Execution |
| :-- | --: | :-- | :-- | :-- |
| DINOv3 letterbox 320 | 0 | [d692a52a](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/d692a52a) | 17 / 20 | reused |
| DINOv3 dual-view 320 | 0 | [bb346444](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/bb346444) | 16 / 20 | reused |
| DINOv3 letterbox 320 | 1 | [60955e11](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/60955e11) | 19 / 20 | complete |
| DINOv3 dual-view 320 | 1 | [a04d0f38](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/a04d0f38) | 18 / 20 | complete |
| DINOv3 letterbox 320 | 2 | [0697bbc2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/0697bbc2) | 17 / 20 | complete |
| DINOv3 dual-view 320 | 2 | [e7f75cfe](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e7f75cfe) | 19 / 20 | complete |
| DINOv3 letterbox 320 | 3 | [3c00a3ce](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/3c00a3ce) | 20 / 20 | complete |
| DINOv3 dual-view 320 | 3 | [c9d04922](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/c9d04922) | 19 / 20 | complete |
| DINOv3 letterbox 320 | 4 | [56f6f0ce](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/56f6f0ce) | 19 / 20 | complete |
| DINOv3 dual-view 320 | 4 | [81db136a](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/81db136a) | 17 / 20 | complete |

The first new job started from clean Git `8014413`; remaining new jobs and aggregate publication use clean `6595a1d`, whose change was documentation only. Scientific source digests remained frozen. Each fold uses only its training labels for target mean/std and dummy age, and validation MAE for checkpoint selection. The fold-0 models are reused byte for byte.

## Artifact and independent verification

**141 restored payload hashes pass; all 15 cloud runs are finished.** The verifier checks all ten fold bundles, two new OOF bundles, two reused global OOF bundles and the fixed-method summary. It independently checks membership, train-only statistics, optimizer groups, epoch/stopping schedules, recorded Git bytes, all seven prediction formulas, fold/site/age-bin metrics, correlations and all nine paired intervals. The [published proof](representation-cv-verification.json) is an exact copy of the completed controller proof.

| New numeric bundle | W&B run | SHA-256 of checksum manifest |
| :-- | :-- | :-- |
| Letterbox OOF | [wz59f7r3](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/wz59f7r3) | `f7fff590dd08eeaa06ba52e25a23372f6991ab92dc2fb2b20e1857f64298e016` |
| Dual-view OOF | [prxl8ll8](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/prxl8ll8) | `a06dec8fb32d9fc0fe83a6e7dcdaa50d6438a3a251823d5df451b55a35079d01` |
| Fixed-method summary | [1eu04w0t](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/1eu04w0t) | `89562dc1284a58461838b5a33cf91216f72255a8e1f01159406f89df45d68004` |

The summary artifact is `orieabyanm-brawijaya-university/orie-dental-age-estimation/stage08e-representation-fivefold-v1:v0`. Original configs, checkpoints and individual predictions stay in ignored project storage and private W&B. No radiographs were uploaded. The 191 pre-training tests and prior pinned GPU/reuse audits remain valid.

## Limits and next decision

These are **validation-selected development OOF estimates after fold-0 screening**. Earlier method selection, overlapping training sets and seed uncertainty remain; conditional bootstrap intervals omit those uncertainties. Secondary intervals have no multiplicity correction. The historical 288-image holdout was already opened by Notebook 06 and is excluded here. These results are not an untouched test or fully nested estimate.

08E is complete. The next methodological step is a separately frozen **08F cross-fitted fusion** study, using this fixed 50/50 blend as a control. No new fusion search, training seed or specialist has started. Multi-seed robustness remains deferred to a separately specified fine-tuning phase.
