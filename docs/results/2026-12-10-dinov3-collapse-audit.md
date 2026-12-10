# DINOv3 collapse audit — 2026-12-10

**Finding:** the saved DINOv3 ConvNeXt failure is a near-collapse of the fine-tuned representation, already present in FP32. Corrected short-run controls provide strong evidence that the shared **2e-4 backbone learning rate** is a trigger in this setting. Lowering only the backbone LR to **3e-5** preserves substantially more feature variation over 32 updates. This has not yet validated a successful full-run rescue recipe.

**[Corrected W&B audit](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/abkw8n80) · [Frozen protocol](../dinov3-audit-protocol.md) · [Configuration](../../configs/dinov3-collapse-audit-v2.yaml) · [Aggregate evidence](dinov3-collapse-audit-verification.json)**

![Corrected training-only canary trajectories](../assets/dinov3-collapse-audit.svg)

## What was checked

- SHA-256 identity of pretrained files, saved best/last checkpoints and frozen feature caches. Original scientific source/config guards still pass.
- Histories and saved validation-prediction variation from 15 native folds plus three fold-0 diagnostics. No new validation predictions or model rankings were generated.
- Initial, best and last fold-0 models for three backbones and two head families: 36 FP32/AMP forward traces, 18 gradient inspections, and 12 saved-checkpoint drift inspections.
- Five corrected training-only canaries, at most 32 real updates each, on the same 16 training images and matched successful-update batch order. All reached 32 updates; no canary weights were saved.
- Both audit cloud artifacts were downloaded and verified: ten payload checksums per artifact. The corrected audit reused unchanged checkpoint evidence from the first audit. All 62 local tests passed.

## 1. Pretrained features and gradients are present

Frozen DINOv3 ConvNeXt features are finite and variable in all 768 coordinates. The saved Ridge probe also produces nonconstant predictions. Strict checkpoint loading and pinned pretrained bytes pass. These observations do not support a missing pretrained load or a constant initial representation.

The saved native fold-0 run completed **1,121 real optimizer updates** and **10 AMP skips**. The diagnostic completed **955 updates** and **two skips**. Saved weights changed and remain finite. FP32 native-model gradient inspection found nonzero gradients in all 180 backbone parameter tensors both initially and in the best checkpoint. There is no evidence that training simply skipped all updates or disconnected the backbone.

The diagnostic zero-initialized head correctly has zero backbone gradients at initialization. After training, its backbone gradients are nonzero. This expected first-step behavior is covered by a regression test and must not be misdiagnosed as an optimizer bug.

## 2. FP16 rounding exposes an already collapsed representation

The following traces use 16 fixed **training** images spanning source/age-bin strata. They are numerical diagnostics, not validation scores. Feature variation is the mean per-coordinate standard deviation of the normalized pooled feature vector across those images.

| Native DINOv3 ConvNeXt state | Precision | Feature variation | Prediction std, years |
| :-- | :-- | --: | --: |
| Pretrained + fresh head | FP32 | 0.316040 | 0.223788 |
| Selected checkpoint, epoch 8 | FP32 | 6.907e-06 | 5.561e-06 |
| Same selected checkpoint | FP16 AMP | 1.939e-05 | 0.0 |

The pooled feature variation falls by about **45,800×** in FP32. Traces locate severe loss of between-image variation through the late stages and final normalization. FP16 then rounds the nearly equal age outputs to an exactly constant prediction. Switching evaluation to FP32 does not recover useful image sensitivity. The saved diagnostic model exhibits the same near-collapse; changing the head/target alone did not rescue ConvNeXt DINOv3.

The native best checkpoint has only about **1.67% relative parameter L2 drift** from initialization, showing that a small global weight change can coexist with a severe functional change. Parameter drift by itself is not a stability guarantee.

## 3. Matched short-run interventions

All canaries start from the same model-specific seed/pretrained state, use raw-age Huber delta 5, AdamW, fixed head LR 2e-4, physical batch 4 and no random augmentation. The sequence of training batches is indexed by successful optimizer updates; AMP skips retry the same batch. Feature variation is evaluated in FP32 at fixed update counts, including for AMP-trained arms.

| Canary | Feature variation after 32 updates | Fraction of initial variation | Prediction std after 32 updates |
| :-- | --: | --: | --: |
| DINOv3 · backbone LR 2e−4 · AMP | 5.04277e-05 | 0.000159561 | 0.000111457 |
| DINOv3 · backbone LR 3e−5 · AMP | 0.136481 | 0.431847 | 1.02233 |
| DINOv3 · frozen backbone · AMP | 0.31604 | 1 | 0.275876 |
| DINOv3 · backbone LR 2e−4 · FP32 | 7.39485e-05 | 0.000233985 | 0.000224538 |
| ImageNet · backbone LR 2e−4 · AMP | 0.220671 | 0.724926 | 3.44203 |

The high-LR DINOv3 arm loses nearly all variation under both AMP and FP32. Freezing the backbone preserves its feature variation exactly, and changing only backbone LR to 3e-5 retains much more variation. This supports the backbone fine-tuning dynamics as the immediate failure path and LR as a controllable trigger in this bounded test. It does not prove that LR is the sole cause across datasets, seeds or training recipes.

The ImageNet arm is a pipeline positive control using the existing torchvision adapter; DINOv3 uses timm. The within-DINOv3 LR comparison isolates LR more directly than the cross-library pretraining comparison.

**Control correction:** initial audit `hk15kjq5` indexed batches by attempt count. Different AMP skips therefore changed which batches received successful updates. Its canaries are preserved as exploratory evidence and superseded by `abkw8n80`. The corrected run reuses the original verified checkpoint traces, checks identical image membership, and repeats only the canaries. Both versions are retained with artifact lineage.

## 4. Historical 07B used a materially different recipe

| Factor | Historical 07B notebook | Server shared recipe / diagnostic |
| :-- | :-- | :-- |
| Backbone / head LR | 3e-5 / 3e-4 | 2e-4 / 2e-4 |
| Head / target | Zero-initialized LN → dropout → linear; standardized age | Native/raw age in primary table; standardized bundle only in diagnostic |
| Training sampler | LDS weighted replacement | Plain shuffled training |
| Physical batch / accumulation | 8 / 2 | 16 / 1 |
| Augmentation | Strong affine + color jitter + gamma + autocontrast | Mild baseline affine + autocontrast |
| Epochs / patience | 15 / 4 | 20 / 5 |
| Checkpoint selection | 0.5 × MAE + 0.5 × macro MAE | MAE |
| Fold training seed | Base + 1000 + fold | Same 20260903 in every fold |

The historical differential LR is confirmed in notebook 07B cells 32/34; head, loader and transforms are in cells 24/28/16. The historical package/pretrained revision lock is incomplete. These multiple changes prevent attributing the old 2.9891 OOF MAE to one factor. The server comparison remains a valid result under its own frozen shared recipe, not an exact historical recipe replay.

## 5. ViT is a separate failure mode

ViT native outputs remain variable and its training loss decreases; it does not share ConvNeXt DINOv3's constant-output failure. Its completed head/target diagnostic improved fold-0 MAE from 6.4046 to 3.1297. The audit confirms finite, connected saved models, but the ConvNeXt LR canary does not establish a causal explanation for ViT. The existing FP32 attention-intermediate compatibility adapter remains recorded and unchanged.

## Recommended next experiment, not launched

Freeze a two-model fold-0 follow-up: **DINOv3 ConvNeXt and ImageNet ConvNeXt**, both using the already tested standardized head/target bundle. Lower only backbone LR to **3e-5**, retain head LR **2e-4**, seed **20260903**, input, sampler, loss definition, epoch budget and MAE selection. Compare with the two completed equal-LR diagnostic controls after optimizer-group computation parity is checked. This adds **two full fold-0 runs**, with results separate from the completed primary OOF table.

If that controlled follow-up is stable and useful, separately freeze matched five-fold confirmation. Neither those runs, a seed sweep, nor stage 08 training were started by this audit.

**Subsequent execution, 2026-12-10:** Orie authorized the proposed two fold-0
runs. Their [separate frozen LR protocol](../convnext-lr-followup.md) passed
optimizer/runtime checks and was launched in the background. This does not
change the audit evidence or add results to the completed native-head ranking.
Both runs subsequently finished; [verified fold-0 results](2026-12-10-convnext-lr-followup.md)
show DINOv3 MAE 2.5871 and ImageNet 3.0140 under the lower-backbone-LR recipe.

## Scope and local files

The corrected canaries saw only 16 training images repeatedly; batch size and augmentation differ from the full runs. Thirty-two stable updates are not evidence of full-run stability or good validation accuracy. Saved best/last checkpoints do not locate the exact first collapse update in the original training stream. The historical holdout was not loaded or evaluated.

```text
runs/dinov3-collapse-audit-v1/     Preserved checkpoint evidence + exploratory canaries
runs/dinov3-collapse-audit-v2/     Corrected matched canaries + reused checkpoint evidence
├── config.json / provenance.json / input-summary.json
├── frozen_features.json / training_runs.json / checkpoints.json
├── forward.json / gradients.json / canaries.json
├── summary.json / checksums.json / result.json
└── restored/                    Verified cloud payload copies
```

Artifacts contain aggregate statistics and provenance, with no radiographs, per-image feature vectors, patient-level rows or canary checkpoints. The original baseline, common-recipe runs, notebooks, image cache and frozen manifests are unchanged.
