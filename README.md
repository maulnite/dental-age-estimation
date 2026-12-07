<div align="center">

# 🦷 Dental Age Estimation

**Reproducible research on panoramic dental radiographs**  
FKG Universitas Brawijaya × International Islamic University Malaysia

![Research](https://img.shields.io/badge/status-reproduction_in_progress-176B87)
![Evaluation](https://img.shields.io/badge/evaluation-group_aware_OOF-4477AA)
[![W&B](https://img.shields.io/badge/tracking-Weights_%26_Biases-F5C542)](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation)

**[Results](RESULTS.md) · [Research map](docs/research-map.md) · [Comparison protocol](docs/comparison-protocol.md) · [Data contract](docs/data-contract.md) · [Run guide](docs/operations.md) · [Experiment ledger](docs/experiment-ledger.md)**

</div>

---

This repository rebuilds a Kaggle research workflow as a traceable server
pipeline: source data → verified cleaning → frozen grouped splits → training
→ predictions and checkpoints → W&B artifacts → documented results.

The starting point is **21 executed notebooks**, covering scanner shortcuts,
cross-site transfer, imbalanced age regression, pretrained backbones,
dual-view models, ensembles, and Grad-CAM. The original files stay intact;
Git contains their output-free reference copies.

**Latest server result:** EfficientNet-B0 completed all five development folds:
pooled OOF MAE **3.0336 years**, RMSE **4.3955 years**, R² **0.9035**
on **1,727 images**. The historical holdout was excluded.
Open **[RESULTS.md](RESULTS.md)** for the report, W&B runs, and local artifact
locations. All five model bundles and the OOF bundle were restored and verified.

![Completed baseline: fold, age, and source errors](docs/assets/baseline-fivefold-oof.svg)

New server experiments follow a [common comparison protocol](docs/comparison-protocol.md):
the same development folds, primary seed, input recipe, training budget, and
evaluation rules within each family. Historical notebooks supply the methods;
exact historical hyperparameter replay is optional and separately labelled.
**Running in background:** the [complete backbone study](docs/backbone-study-plan.md),
six frozen probes, five-fold comparison, and controlled-head diagnostics,
all with training seed **20260903**. Screening summarizes the same fold-0
runs; multi-seed is deferred to later fine-tuning robustness. It covers
07A–07B; other research branches follow separately. See the [launch record](docs/results/2026-12-07-backbone-launch.md). Its pretrained weights,
source hashes, and ten real-batch GPU checks are frozen. See the
[background execution guide](docs/backbone-execution.md) for launch, status,
and recovery commands.

## Research snapshot

![Cohort age distribution and frozen development folds](docs/assets/cohort-overview.svg)

| Cohort / result | Historical notebook evidence |
| :-- | :-- |
| Raw → CLEAN V2 → CLEAN V3 | 2,123 → 2,024 → 2,015 images |
| Development / historical holdout | 1,727 / 288 images |
| Global ConvNeXt blend, development OOF | MAE ≈ **2.8902 years** |
| Global + dual-view blend, development OOF | MAE ≈ **2.7986 years** |
| Frozen EfficientNet, historical holdout | MAE **3.232 years**, 95% CI [2.842, 3.662] |

These are **historical model results**. The 07B/08E MAEs were recomputed from
original OOF CSVs recovered from Kaggle; the corresponding model training has
not yet been rerun here. The 15 checkpoint files from 08G.1 were also recovered
and backed up. See the [recovery report](docs/legacy-recovery.md).
The historical holdout was already evaluated in Notebook 06. The default
server workflow stays on development data. See the [evaluation contract](docs/data-contract.md)
before comparing scores or making confirmatory claims.

## Repository layout

```text
configs/              Explicit data, training, and W&B configuration
src/dental_age/       Server pipeline
scripts/              Setup and provenance utilities
tests/                Data leakage and pipeline checks
docs/                 Research map, protocol, results, operating guide
notebooks/archive/    Sanitized historical notebook references
data/                 Local source data and split manifests      [ignored]
runs/                 Per-run configs, predictions, checkpoints  [ignored]
artifacts/            Recovered weights, verified restores, caches [ignored]
reference-notebook/   Unmodified original Kaggle notebooks       [ignored]
```

## Tracking from the beginning

Server runs use the research account's workspace:

- Entity: `orieabyanm-brawijaya-university`
- Project: `orie-dental-age-estimation`
- Separate groups and unique run IDs distinguish server stages.

The notebook destination was `rizalespeub-brawijaya-university` with the same
project name. Its API returned 403 for the new account; Orie authorized the
new workspace on 2026-12-07. Historical notebook evidence stays in the research
map; legacy cloud runs/artifacts have not been recovered.

Training must record its resolved config, Git revision, data/split digests,
seed, environment, epoch metrics, predictions, and checkpoint checksums.
Model artifacts provide a remote backup. Raw radiographs stay on the server.

## Start here

The server implements verified data preparation and a checkpointed five-fold
torchvision development baseline. The remaining historical experiment suite is
mapped in the research plan and is not yet ported to the server CLI.

```bash
# Use the prepared project environment on this server.
# One-time login; skip when the project credential already exists.
.venv/bin/python scripts/login_wandb.py
.venv/bin/python -m pytest -q
.venv/bin/python -m dental_age.cli train --smoke
# Inspect the completed study; no training is repeated.
.venv/bin/python scripts/status_baseline_cv.py
```

For a fresh dataset, source access, immutable download provenance, and manifest
preparation or training, follow the [run guide](docs/operations.md). The current HF profile
returns 404 for the supplied dataset; the initial audit uses the original
notebooks' Kaggle source and records this deviation explicitly.

| Server milestone | State |
| :-- | :-- |
| 21 notebook references + original SHA-256 provenance | Archived; original files preserved |
| Raw file hashes and image decoding | 2,123 / 2,123 verified |
| CLEAN V3 and grouped development split | 2,015 images; 1,727 development; leakage 0 |
| Cloud W&B access | Private project active; audit and GPU smoke runs finished online |
| Historical recovery | 07B/08E OOF + 15 checkpoint files from 08G.1; all 1,727 development folds confirmed |
| Checkpoint recovery | Five model bundles + OOF bundle restored; all listed checksums matched |
| Validation checks | 36 local tests passed; optional CI template in `ci/` |
| Scientific baseline | Five-fold EfficientNet-B0: pooled OOF MAE **3.034 years**, 1,727 images |
| Full historical experiment suite | Research map complete; remaining stages await their ports |

Each development image has one OOF prediction; each fold's validation MAE also
selects its checkpoint. This remains a development estimate. The model recipe
differs from historical 07B, whose recovered scores are reported separately.
See the [five-fold report](docs/results/2026-12-07-baseline-fivefold.md) for the
configuration, subgroup errors, execution amendment, and artifact references.

This is research software. Dataset access and redistribution follow the
source institutions' permissions; no dataset or license grant is bundled here.
