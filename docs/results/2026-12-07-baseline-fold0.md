# Server baseline — 2026-12-07

[W&B run](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e94464b8) · [Source commit](https://github.com/maulnite/dental-age-estimation/commit/533fd10656e7c91d134194de8d2d30a526d868e4) · [Config](../../configs/baseline.yaml)

EfficientNet-B0 with ImageNet initialization completed the first server development baseline. The best checkpoint was selected at epoch 20 by validation MAE. The historical holdout was excluded.

## Result

| Metric | Value |
| :-- | --: |
| Validation images | 345 |
| Training images | 1,382 |
| MAE (years) | 2.7152 |
| RMSE (years) | 3.9234 |
| R² | 0.9174 |
| Bias (years) | -0.2386 |
| Six-bin macro MAE (years) | 3.7066 |
| Within ±2 years | 53.62% |
| Within ±5 years | 83.48% |
| Train-median dummy MAE (years) | 10.2049 |
| Completed / selected epoch | 20 / 20 |

![Training curves](../assets/baseline-fold0-training.svg)

## Protocol

- CLEAN V3: 2,015 unique images; historical near-duplicate groups retained.
- Development: 1,727 images; validation CV fold 0; training uses folds 1–4.
- Seed 20260903; torchvision EfficientNet-B0; full panorama, 512 × 256.
- Huber δ=5 years; AdamW lr=2e-4, weight decay=1e-4; cosine minimum lr=1e-6.
- Batch 16; 20 epochs maximum; patience 5; selection by validation MAE.
- CUDA AMP; deterministic algorithms; CPU threads=4; GPU allocator cap=20%.
- Sum of measured epoch durations: 26.26 minutes on the shared A100; excludes setup and artifact finalization.

The model recipe follows Notebook 01 on the 07B development protocol. This differs from the original Notebook 01 CLEAN V2 split and seed. Later recovery confirmed every current development sample and CV fold against original 07B/08E OOF files; no split or training hyperparameter was changed during this run.

This is a validation-selected, single-fold development result. It is not a complete five-fold OOF score or an independent holdout evaluation. The best epoch equals the configured epoch cap, so the run does not establish a convergence limit.

## Subgroups

| Group | n | MAE (years) | Bias (years) |
| :-- | --: | --: | --: |
| source: fkg_ub | 75 | 1.9126 | -0.1276 |
| source: iium | 270 | 2.9381 | -0.2694 |
| age_bin: 0–10 | 24 | 1.1517 | -0.0663 |
| age_bin: 10–18 | 32 | 1.4701 | 0.8968 |
| age_bin: 18–30 | 172 | 1.9841 | 0.5757 |
| age_bin: 30–45 | 72 | 3.7556 | -1.3497 |
| age_bin: 45–60 | 37 | 4.8052 | -1.3431 |
| age_bin: 60+ | 8 | 9.0727 | -7.6945 |

Older-age performance remains weaker; the 60+ bin contains only 8 validation images. The extra `adult_tail_macro_mae` field in this first server run uses the 45+ macro definition (6.9389 years). Historical notebooks use a 30+ macro definition under a similar name; see [metric definitions](../metrics.md).

## Artifacts and reproducibility

- Local run directory: `runs/20261207T065843Z-baseline-efficientnet-development-f0-e94464b8`.
- Versioned W&B bundle: `orieabyanm-brawijaya-university/orie-dental-age-estimation/server-baseline-efficientnet-development-f0-e94464b8:v0`.
- Training Git state: clean commit `533fd10656e7c91d134194de8d2d30a526d868e4`.
- Data provenance: `server-cleanv3-provenance:v0`; audit run `d82zs0m2`.
- Development manifest SHA-256: `375169d0dfd5dee6589bfcdf18cd5d40aca0ea96cff35ca395bc03b7c1d65e43`.
- Best checkpoint SHA-256: `0ac69c960547483c9728ae2c5551c63a755e727d667ac8b34094ce213bae6d92`.
- Remote restore verified all 9 checksummed files, including best/last checkpoints and predictions.

```bash
.venv/bin/python scripts/restore_run.py e94464b8
.venv/bin/python scripts/plot_training.py runs/20261207T065843Z-baseline-efficientnet-development-f0-e94464b8
```

Raw radiographs and patient-level prediction files remain outside Git. Aggregate results and reproducible plotting code are committed. The next training milestone is a pre-specified five-fold confirmation, followed by modular ports of the historical 07B/08E recipes.
