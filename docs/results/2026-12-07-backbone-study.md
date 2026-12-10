# Six-backbone study — completed 2026-12-07

The complete harmonized 07A → 07A.1 → 07B backbone study finished at **23:17:03 UTC on 2026-12-07**. Results and restored backup copies were independently rechecked on 2026-12-10. All **35 new jobs** completed: six frozen probes, 25 native-head fold runs and four head/target diagnostics. Five completed EfficientNet folds were reused, giving **30 native results across six models**. Only training seed **20260903** was used.

**ConvNeXt-Tiny ImageNet has the lowest pooled OOF MAE: 2.8927 years.** EfficientNet retains slightly lower RMSE and lower age-bin/tail errors. Both DINOv3 models perform poorly under the shared recipe; these failed outcomes remain in the comparison. They do not establish that DINOv3 is intrinsically worse.

**[W&B final study](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/b5n9c3kq) · [Frozen specification](../../configs/backbone-study.yaml) · [Execution details](../backbone-execution.md) · [Verification evidence](backbone-study-verification.json)**

![Six-backbone pooled development OOF MAE](../assets/backbone-study-oof.svg)

## Primary comparison: native head, five-fold OOF

Every model has exactly one prediction for each of the same 1,727 development images, with frozen fold membership and near-duplicate groups. The historical holdout was excluded. The same fold selects its checkpoint, so these are validation-selected development estimates.

| Model / pretraining | MAE | RMSE | R² | Macro MAE | 45+ macro MAE | OOF run |
| :-- | --: | --: | --: | --: | --: | :-- |
| ConvNeXt-Tiny · ImageNet | 2.8927 | 4.4023 | 0.9032 | 4.1281 | 8.4514 | [wp12na3u](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/wp12na3u) |
| DenseNet-121 · ImageNet | 2.9971 | 4.4277 | 0.9021 | 4.0429 | 7.7899 | [uct9ku8m](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/uct9ku8m) |
| EfficientNet-B0 · ImageNet | 3.0336 | 4.3955 | 0.9035 | 3.7688 | 6.6815 | [7i7qdddo](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/7i7qdddo) |
| ResNet-50 · ImageNet | 3.1214 | 4.4815 | 0.8997 | 3.7762 | 6.5622 | [2rg7b172](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/2rg7b172) |
| ViT-S/16 · DINOv3 | 6.5754 | 9.9010 | 0.5103 | 11.1297 | 24.9046 | [p99ztsp6](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/p99ztsp6) |
| ConvNeXt-Tiny · DINOv3 | 10.6616 | 14.6788 | -0.0764 | 18.7392 | 34.8048 | [jsv2vvmi](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/jsv2vvmi) |

ConvNeXt ImageNet improves pooled MAE by **0.1409 years** relative to EfficientNet. The existing paired bootstrap over 1,708 near-duplicate groups (1,000 draws) gives a conditional difference interval of **[−0.2674, −0.0266] years**. The ConvNeXt–DenseNet interval **[−0.2196, +0.0094]** crosses zero. These exploratory intervals condition on the fitted predictions; they do not measure training-seed robustness, correct for all comparisons, or establish generalization to a new test cohort.

ConvNeXt ImageNet has worse 45+ macro MAE (**8.4514**) than EfficientNet (**6.6815**), despite lower pooled MAE. Ranking only the overall average would hide this tradeoff.

## Frozen-feature probes: validation fold 0 only

The backbone stays frozen. A StandardScaler + Ridge pipeline is selected by grouped inner five-fold CV within the 1,382-image training partition, then scored on 345 outer-validation images. Scalers are fitted inside inner training splits. These single-fold probe scores are a separate family from primary five-fold fine-tuning.

| Model / pretraining | Probe MAE | Run |
| :-- | --: | :-- |
| EfficientNet-B0 · ImageNet | 4.3361 | [61ae8c6e](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/61ae8c6e) |
| ConvNeXt-Tiny · ImageNet | 4.5567 | [433ee7ba](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/433ee7ba) |
| DenseNet-121 · ImageNet | 4.9464 | [ed48f019](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ed48f019) |
| ResNet-50 · ImageNet | 4.9954 | [7f0f0ee1](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/7f0f0ee1) |
| ViT-S/16 · DINOv3 | 5.0905 | [a90a37a4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/a90a37a4) |
| ConvNeXt-Tiny · DINOv3 | 5.7514 | [187c44f3](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/187c44f3) |

## Head/target diagnostic: validation fold 0 only

This family changes the head to LayerNorm → Dropout(0.2) → a zero-initialized linear output, with training-only target standardization and the specified standardized Huber loss. It changes multiple factors together; it does not isolate which factor caused a change. The four diagnostics are compared with their native fold-0 controls, not substituted into the primary OOF ranking.

| Model / pretraining | Native control MAE | Diagnostic MAE | Difference | Diagnostic run |
| :-- | --: | --: | --: | :-- |
| EfficientNet-B0 · ImageNet | 2.7152 | 2.9313 | +0.2161 | [c1a1c4ee](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/c1a1c4ee) |
| ConvNeXt-Tiny · ImageNet | 2.6481 | 2.7140 | +0.0659 | [5c2d6732](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/5c2d6732) |
| ViT-S/16 · DINOv3 | 6.4046 | 3.1297 | -3.2749 | [28d8dfa0](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/28d8dfa0) |
| ConvNeXt-Tiny · DINOv3 | 10.2164 | 10.2005 | -0.0159 | [153da947](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/153da947) |

ViT improves markedly under this diagnostic (**6.4046 → 3.1297** on fold 0), which is evidence of recipe sensitivity. ConvNeXt DINOv3 remains collapsed: each primary fold has constant predictions, and the diagnostic fold-0 prediction standard deviation is also zero. Frozen ConvNeXt DINOv3 features still support a nonconstant Ridge probe, so the observed fine-tuning failure is not proof that the frozen representation contains no age information. At completion the causal mechanism was unresolved. The subsequent [2026-12-10 technical audit](2026-12-10-dinov3-collapse-audit.md) locates representation collapse and demonstrates short-run backbone-LR sensitivity. No full rescue training has been launched.

## Reproducibility and stored evidence

All **47 restored cloud bundles** were rechecked locally on 2026-12-10: **411 payload SHA-256 values matched**. All six primary OOF files were independently aligned to the frozen manifest, checked for complete coverage, and their metrics recomputed. The final aggregate has 12 verified payloads. No new training or seed replicas were launched during this inspection.

- Seed 20260903 throughout; no additional training-seed replicas. Multi-seed robustness remains deferred.
- No backbone was removed based on a poor intermediate result. Fold-0 screening summarizes the existing CV jobs and adds no training.
- The ViT FP32 attention intermediates required by the pinned Torch runtime and the probe CSV serialization repair are explicit in the execution guide. The first probe was recovered without refitting, with original-artifact lineage.
- All final outputs and weights remain inside this project. Radiographs were not uploaded to W&B, and no patient-level data or model weights are added to Git.
- This report publishes aggregate values only; the private W&B final bundle retains numerical comparisons and provenance.

```text
runs/backbone-study-single-seed-v1/
├── status.json                 Complete: 35 new jobs + five reused baseline folds
├── jobs/                       Per-probe / fold / diagnostic outputs
├── aggregates/<model-id>/      Five new model OOF bundles
└── aggregate/
    ├── native-oof.csv
    ├── frozen-probes.csv
    ├── head-diagnostics.csv
    ├── fold0-screening.csv
    ├── paired-error-bootstrap.csv
    ├── residual-correlation.csv
    ├── absolute-error-correlation.csv
    ├── combined_oof_predictions.csv
    └── checksums.json / result.json

artifacts/restored/<run-id>/RESTORE_VERIFICATION.json
```

The reused EfficientNet aggregate remains in `runs/baseline-efficientnet-fivefold-v1/aggregate/`. The source snapshot for this publication is the completed final study artifact, not a retraining or a new experimental selection.
