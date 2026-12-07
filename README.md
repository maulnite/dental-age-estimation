<div align="center">

# 🦷 Dental Age Estimation

**Reproducible research on panoramic dental radiographs**  
FKG Universitas Brawijaya × International Islamic University Malaysia

![Research](https://img.shields.io/badge/status-reproduction_in_progress-176B87)
![Evaluation](https://img.shields.io/badge/evaluation-group_aware_OOF-4477AA)
[![W&B](https://img.shields.io/badge/tracking-Weights_%26_Biases-F5C542)](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation)

**[Results](RESULTS.md) · [Research map](docs/research-map.md) · [Data contract](docs/data-contract.md) · [Run guide](docs/operations.md) · [Experiment ledger](docs/experiment-ledger.md)**

</div>

---

This repository rebuilds a Kaggle research workflow as a traceable server
pipeline: source data → verified cleaning → frozen grouped splits → training
→ predictions and checkpoints → W&B artifacts → documented results.

The starting point is **21 executed notebooks**, covering scanner shortcuts,
cross-site transfer, imbalanced age regression, pretrained backbones,
dual-view models, ensembles, and Grad-CAM. The original files stay intact;
Git contains their output-free reference copies.

**Latest server result:** EfficientNet-B0 completed 20 epochs on development
fold 0: validation MAE **2.7152 years** (345 images).
Open **[RESULTS.md](RESULTS.md)** for the report, training curves, W&B run, and
the location of local checkpoints and predictions.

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

The first milestone implements verified data preparation and a checkpointed
torchvision development baseline. The remaining historical experiment suite is
mapped in the research plan and is not yet ported to the server CLI.

```bash
# Use the prepared project environment on this server.
# One-time login; skip when the project credential already exists.
.venv/bin/python scripts/login_wandb.py
.venv/bin/python -m pytest -q
.venv/bin/python -m dental_age.cli train --smoke
.venv/bin/python -m dental_age.cli train --config configs/baseline.yaml --fold 0
```

For a fresh dataset, source access, immutable download provenance, and manifest
preparation, follow the [run guide](docs/operations.md). The current HF profile
returns 404 for the supplied dataset; the initial audit uses the original
notebooks' Kaggle source and records this deviation explicitly.

| Server milestone | State |
| :-- | :-- |
| 21 notebook references + original SHA-256 provenance | Archived; original files preserved |
| Raw file hashes and image decoding | 2,123 / 2,123 verified |
| CLEAN V3 and grouped development split | 2,015 images; 1,727 development; leakage 0 |
| Cloud W&B access | Private project active; audit and GPU smoke runs finished online |
| Historical recovery | 07B/08E OOF + 15 checkpoint files from 08G.1; all 1,727 development folds confirmed |
| Checkpoint recovery | Baseline bundle restored from W&B; all 9 file checksums matched |
| Validation checks | 16 local tests passed; optional CI template in `ci/` |
| Scientific baseline | EfficientNet-B0 fold 0: validation MAE **2.715 years**, 20 epochs |
| Full historical experiment suite | Research map complete; remaining stages await their ports |

The new baseline uses 1,382 training and 345 validation images, selecting by
validation MAE. Its score is a single-fold development estimate. Compare it
within that protocol; it does not replace the historical five-fold OOF results.
See the [server experiment report](docs/results/2026-12-07-baseline-fold0.md)
for configuration, subgroup metrics, training curves, and artifact references.

This is research software. Dataset access and redistribution follow the
source institutions' permissions; no dataset or license grant is bundled here.
