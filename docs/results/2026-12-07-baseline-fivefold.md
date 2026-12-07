# EfficientNet-B0 five-fold development baseline

Completed **2026-12-07**. Pooled development OOF MAE is **3.0336 years** on
**1,727 images**, with exactly one validation prediction per image. All five
model bundles and the aggregate OOF bundle were restored from private W&B and
their listed SHA-256 values matched. The historical holdout was excluded.

**[W&B summary run](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/7i7qdddo)
· [Frozen protocol](../baseline-cv-protocol.md)
· [Training configuration](../../configs/baseline.yaml)
· [Execution amendment](../pixel-cache-execution.md)**

## Pooled OOF results

| Metric | EfficientNet-B0 | Fold-specific train-median dummy |
| :-- | --: | --: |
| MAE, years | **3.0336** | 10.6651 |
| RMSE, years | 4.3955 | 14.7941 |
| R² | 0.9035 | −0.0934 |
| Bias, prediction − target, years | −0.2326 | −4.3161 |
| Macro age-bin MAE, years | 3.7688 | 18.7877 |
| Within ±1 year | 27.50% | 8.92% |
| Within ±2 years | 49.39% | 19.46% |
| Within ±5 years | 81.24% | 41.34% |
| 45+ macro age-bin MAE, years | 6.6815 | 35.2319 |
| Historical 30+ macro age-bin MAE, years | 5.8662 | 27.7861 |

![Fold, age-bin, and source OOF errors](../assets/baseline-fivefold-oof.svg)

The primary result is computed from all OOF rows together. The unweighted mean
of the five fold MAEs is 3.0333 years; their sample standard deviation is
0.3097 years. That standard deviation is **not** a confidence interval.
The dummy uses only each fold's training labels to compute its median.
Tail metrics average bin MAEs, rather than pooling all tail images; see
[metric definitions](../metrics.md).

## Per-fold results

| Fold | Train / validation | MAE | RMSE | R² | Selected / completed epoch | Training Git | W&B run |
| :-- | --: | --: | --: | --: | --: | :-- | :-- |
| 0 | 1,382 / 345 | 2.7152 | 3.9234 | 0.9174 | 20 / 20 | `533fd10` | [e94464b8](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e94464b8) |
| 1 | 1,379 / 348 | 2.9356 | 4.0815 | 0.9268 | 16 / 20 | `a009767` | [55ce3a6d](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/55ce3a6d) |
| 2 | 1,384 / 343 | 2.9074 | 4.4282 | 0.8876 | 13 / 18 | `5567edc` | [cf5af2f4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/cf5af2f4) |
| 3 | 1,381 / 346 | 3.5390 | 5.1733 | 0.8628 | 4 / 9 | `a7b594e` | [956f64ce](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/956f64ce) |
| 4 | 1,382 / 345 | 3.0696 | 4.2639 | 0.9159 | 19 / 20 | `3f0894d` | [de3d60f2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/de3d60f2) |

Fold 0 reuses the [first server run](2026-12-07-baseline-fold0.md). Folds 1–4
were each trained once, sequentially. Fold 3's earlier selected checkpoint and
higher error are retained under the same stopping rule. No fold was rerun to
improve its score. Across all five runs, 87 epochs completed; recorded epoch
durations sum to 150.92 minutes, excluding setup, checkpoint writing, uploads,
recovery, and reporting. Shared-host load varied, so this is not a speed benchmark.

## Cohort and model recipe

The source is Kaggle `orieabyanmaulana/dental-riset`: 2,123 raw images →
2,024 CLEAN V2 → 2,015 CLEAN V3 → 1,727 development / 288 historical holdout.
The supplied Hugging Face repository returned 404 through the current
authenticated profile; equivalence to an HF revision remains unverified.
All 1,727 development IDs, ages, sources, near-duplicate groups, and fold
assignments match recovered original 07B/08E OOF files. Connected pHash groups
prevent candidate duplicates crossing folds; patient identity remains unknown.

Every fold uses the same seed **20260903**, torchvision EfficientNet-B0
ImageNet default weights, RGB input at **512 W × 256 H**, ImageNet normalization,
mild affine augmentation (3°, 2% translation, scale 0.97–1.03), and random
autocontrast (p=0.15). Training uses Huber loss (δ=5), AdamW (LR 2e−4,
weight decay 1e−4), cosine scheduling to 1e−6, batch 16, CUDA AMP, gradient
clipping at 5, maximum 20 epochs, and patience 5. The selected checkpoint must
improve validation MAE by more than 1e−4. CPU threads are capped at 4 and the
CUDA allocator at 20% of the shared A100; other users' processes were preserved.

This implements the Notebook 01 model recipe on confirmed 07B development
folds. Notebook 01 used CLEAN V2/seed 42; original 07B used 15 epochs,
patience 4, backbone LR 3e−5, and head LR 3e−4. Therefore this is a **new
baseline on the historical folds**, not an exact reproduction of either
notebook's reported score. Historical recovered scores remain separate in the
[recovery report](../legacy-recovery.md).

## Execution changes and checks

Folds 0–2 read raw images. Folds 3–4 use a lossless, deterministic RGB/resize
cache under a [separately frozen execution specification](../../configs/baseline-cv-cache-execution.yaml).
All 1,727 cached images passed pixel readback checks. A real-data comparison
of 40 images at epochs 1, 7, and 20, using shuffled batches and two workers,
produced 120 bitwise-identical augmented tensor pairs with identical labels
and ordering. Cached pixels remain local; only the aggregate audit was uploaded.

The [source verification](../baseline-source-verification.json) confirms
identical ASTs for seven scientific helper functions and the entire training
epoch loop, byte-identical metric code, and matching recorded library versions
across all five runs. The original scientific configuration and protocol
snapshot remain unchanged; both loader source hashes and the cache proof are
included in the aggregate artifact.

Fold 1 completed training before W&B 0.23.1 rejected artifact client IDs reused
by seeded global randomness. A project-local tracking fix isolates artifact ID
generation without changing installed packages or training randomness. Its
original cloud run was resumed only to upload the preserved files, with no
retraining. See [upload recovery and SDK compatibility](../operations.md#seeded-wb-artifact-compatibility).

## Subgroup results and interpretation

| Source | Images | MAE, years | Bias, years |
| :-- | --: | --: | --: |
| FKG UB | 383 | 2.6519 | −0.6280 |
| IIUM | 1,344 | 3.1424 | −0.1199 |

| Age bin | Images | MAE, years | Bias, years |
| :-- | --: | --: | --: |
| [0, 10) | 145 | 1.1278 | +0.0916 |
| [10, 18) | 164 | 1.6202 | +0.9908 |
| [18, 30) | 794 | 2.2664 | +0.6494 |
| [30, 45) | 400 | 4.2355 | −0.8085 |
| [45, 60) | 166 | 5.0098 | −2.1066 |
| 60+ | 58 | 8.3532 | −7.2414 |

Errors and underestimation increase in older age groups, particularly the
58 images aged 60+. These observations motivate further investigation; they
do not establish a cause or a validated correction. Both sources participate
in training folds, so these source-specific scores do not measure external
cross-site generalization.

Each validation fold also selects its checkpoint. These results are explicitly
`validation-selected-development-oof`, from a cohort already used for
historical model selection. Notebook 06 previously evaluated the historical
holdout; this study did not load it for inference and cannot make a fresh
test-set claim. See the [evaluation contract](../data-contract.md).

## Artifacts and verification

All files below are local to the repository root. Patient-level outputs and
weights are excluded from Git; reports and aggregate figures are committed.

```text
runs/baseline-efficientnet-fivefold-v1/
├── status.json                       Completed fold/run locations
├── protocol.json                     Original frozen protocol snapshot
├── execution-amendment.json           Pinned cache execution amendment
├── logs/                             Controller, training, recovery logs
├── oof-independent-verification.json  Direct numeric/coverage checks
├── remote-completion-verification.json Cloud completion and restore checks
└── aggregate/
    ├── oof_predictions.csv           1,727 rows in frozen manifest order
    ├── metrics.json                  Pooled model and dummy metrics
    ├── fold_metrics.csv              Five fold summaries
    ├── subgroup-metrics.json         Age and source metrics
    ├── input-runs.json               Five source runs, revisions, checksums
    ├── protocol.json                 Original protocol
    ├── execution-amendment.json      Execution specification
    ├── preprocessing-cache-audit.json
    ├── augmentation-equivalence.json
    ├── provenance.json               Clean aggregation Git and environment
    ├── checksums.json                Ten payload SHA-256 values
    └── result.json                   W&B artifact and completion record
```

Aggregate run: **`7i7qdddo`**, clean aggregation Git **`3111ee8`**.
Versioned artifact under `orieabyanm-brawijaya-university/orie-dental-age-estimation`:
**`baseline-efficientnet-fivefold-v1:v0`**. Its lineage includes all five
versioned model bundles. Individual model directories also retain best/last
full-state checkpoints, history, config, provenance, and validation predictions.

| Frozen file | SHA-256 |
| :-- | :-- |
| Development manifest | `375169d0dfd5dee6589bfcdf18cd5d40aca0ea96cff35ca395bc03b7c1d65e43` |
| Aggregate OOF predictions | `c9d6f3c209d3b95e82d4a4a62c6dd8baf9421d8986dbd558e0d5ae8e4d44e89e` |

Independent verification confirmed all 1,727 unique IDs in manifest order,
correct labels/source/group/fold values, finite predictions, zero groups
spanning folds, correct fold-specific dummy medians, and direct NumPy
MAE/RMSE matching the reported values. All six cloud runs are finished.
Each model restore matched nine payload checksums; the OOF restore matched
ten. Evidence is in `artifacts/restored/<run-id>/RESTORE_VERIFICATION.json`.
The final local suite passed **36 tests**, Python compilation, and whitespace checks.

```bash
.venv/bin/python scripts/status_baseline_cv.py
.venv/bin/python scripts/plot_cv.py
# For a future restore, use a fresh destination; existing restores are preserved.
.venv/bin/python scripts/restore_run.py 7i7qdddo --output artifacts/restored/7i7qdddo-new-check
```
