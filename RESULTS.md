# Experiment results

Five-fold baseline confirmation is in progress under the
[frozen protocol](docs/baseline-cv-protocol.md). Fold 0 is reused; folds 1–4
run sequentially. Live local status is
`runs/baseline-efficientnet-fivefold-v1/status.json` and training output is
in its `logs/` subdirectory. A complete OOF score will be reported only after
all 1,727 development images have validated out-of-fold predictions.

Completed folds, each with a verified W&B model bundle:

| Fold | Validation images | MAE (years) | Selected / completed epoch | Run |
| :-- | --: | --: | --: | :-- |
| 0 | 345 | 2.7152 | 20 / 20 | [e94464b8](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e94464b8) |
| 1 | 348 | 2.9356 | 16 / 20 | [55ce3a6d](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/55ce3a6d) |
| 2 | 343 | 2.9074 | 13 / 18 | [cf5af2f4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/cf5af2f4) |
| 3 | 346 | 3.5390 | 4 / 9 | [956f64ce](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/956f64ce) |

Fold 1's completed training was preserved after a W&B client-ID upload error;
its bundle was uploaded by resuming the same cloud run without retraining.
All four completed model bundles were downloaded and all nine listed checksums
matched for each. The full OOF score is still pending fold 4. Folds 3–4 use
an [audited, pixel-equivalent resize cache](docs/pixel-cache-execution.md);
the scientific model configuration and validation protocol are unchanged.

## First server baseline — completed 2026-12-07

**EfficientNet-B0 · development fold 0 · 20 epochs**

| Metric | Result |
| :-- | --: |
| Validation MAE | **2.7152 years** |
| Validation RMSE | 3.9234 years |
| R² | 0.9174 |
| Training / validation images | 1,382 / 345 |
| Selected / completed epoch | 20 / 20 |

[Full report and subgroup results](docs/results/2026-12-07-baseline-fold0.md) ·
[W&B run](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e94464b8) ·
[Training configuration](configs/baseline.yaml)

![Baseline training curves](docs/assets/baseline-fold0-training.svg)

This score uses one development validation fold, with checkpoint selection by
validation MAE. Five-fold training is not yet complete. The historical holdout
was excluded.

## Find the local files

Open this directory on the server, relative to the repository root:

```text
runs/20261207T065843Z-baseline-efficientnet-development-f0-e94464b8/
├── best.pt                     Selected model and full training state
├── last.pt                     Final model and full training state
├── best-metrics.json           Aggregate validation metrics
├── subgroup-metrics.json       Metrics by source and age bin
├── validation_predictions.csv  Per-image validation predictions
├── history.csv                 Epoch metrics and timing
├── config.json                 Resolved run configuration
├── provenance.json             Git, environment, data and split identity
├── checksums.json              Artifact SHA-256 values
└── result.json                 Completion status and selected epoch
```

`runs/` is excluded from Git, so these files exist locally but are not shown in
the GitHub file browser. Some editor search views may also omit ignored files.
The reports and aggregate figures are committed here; model bundles are backed
up to the private W&B project. The baseline bundle was downloaded again and all
nine listed file checksums matched. Its local restore proof is
`artifacts/restored/e94464b8/RESTORE_VERIFICATION.json`.

For all experiment stages and recovered Kaggle results, see the
[experiment ledger](docs/experiment-ledger.md) and
[historical recovery report](docs/legacy-recovery.md).

All project work stays in this repository: `src/`, `scripts/`, and `configs/`
hold the implementation; `data/` holds the dataset and frozen splits;
`runs/` holds server runs; and `artifacts/` holds recovered outputs, verified
restores, and project caches. See the [storage guide](docs/operations.md#workspace-storage).
