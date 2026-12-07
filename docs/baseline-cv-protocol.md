# EfficientNet-B0 five-fold development baseline

**Completed:** see the [five-fold result report](results/2026-12-07-baseline-fivefold.md).
The original frozen specification below is retained for provenance.

Frozen on 2026-12-07 before starting folds 1–4. The completed fold 0 is reused
without retraining. This extends the first server baseline to all 1,727
development images. The historical holdout remains excluded.

The executable specification is [baseline-cv.yaml](../configs/baseline-cv.yaml).
Its hashes pin the baseline configuration, training implementation, metric
implementation, and development manifest. The training and metric source files
are byte-identical to the completed fold 0 versions. Subsequent data-module
changes only annotate the historical fold verification status; frozen
development manifests are unchanged.

## Fixed experiment

- EfficientNet-B0 with ImageNet initialization; full panorama 512 × 256.
- Same seed 20260903 and baseline hyperparameters for every fold.
- Huber δ=5; AdamW lr=2e-4, weight decay=1e-4; cosine minimum lr=1e-6.
- Batch 16; maximum 20 epochs; patience 5; best validation MAE with the
  existing 1e-4 improvement threshold.
- No fold-specific tuning, changed epoch budget, LDS, or ensemble selection.
- Train one fold at a time; CPU threads=4 and GPU allocator cap=20%.

| Validation fold | Train images | Validation images | Action |
| :-- | --: | --: | :-- |
| 0 | 1,382 | 345 | Reuse completed run `e94464b8` |
| 1 | 1,379 | 348 | Train from ImageNet initialization |
| 2 | 1,384 | 343 | Train from ImageNet initialization |
| 3 | 1,381 | 346 | Train from ImageNet initialization |
| 4 | 1,382 | 345 | Train from ImageNet initialization |

## Acceptance and reporting

Every fold must have a completed scientific run, matching configuration and
manifest, verified artifact checksums, complete validation predictions, and no
group overlap between its training and validation sets. Fold assignments,
ages, sources, and age bins must match the frozen development manifest.

Each development image contributes exactly one prediction from its assigned
validation fold. Compute pooled MAE, RMSE, R², bias, observed-bin macro MAE,
within-1/2/5-year accuracy, and source/age-bin subgroup metrics from these
predictions. Also report per-fold metrics and a train-median dummy prediction
computed independently from each fold's training labels. Keep 30+ historical
tail macro MAE and 45+ tail macro MAE explicitly named.

The resulting OOF score is a validation-selected development estimate.
Per-fold checkpoint selection uses that fold's labels, and this research
cohort has already supported earlier model selection. It is not an untouched
test score. The original 07B EfficientNet recipe differs from this Notebook 01
recipe, even though development membership and folds match.

Retain per-fold predictions and best/last checkpoints in `runs/`, back up each
fold to W&B, then create a separate aggregate OOF artifact with lineage to the
five model bundles. Commit only aggregate reports and figures to GitHub.

## Execution amendment — 2026-12-07

After profiling CPU image loading, a deterministic resize cache was built and
audited for all 1,727 development images. Every stored RGB resize matched its
canonical pixel hash. An additional real-data check compared 120 augmented
image-tensor pairs from 40 images at epochs 1, 7, and 20 using shuffled batches
of 16 and two workers: images, labels, and ordering were bitwise identical.

Folds 0–2 retain the original raw-image path. Folds 3–4 may use the cache only
through the separately frozen [execution specification](../configs/baseline-cv-cache-execution.yaml).
This changes the optional loading path and its trainer source digest, while
preserving all model hyperparameters, resize output, augmentation, sampler
seeds, optimizer update rules, and checkpoint-selection rules. The original source
specification and local protocol snapshot remain intact. The full audit and
equivalence proof accompany the aggregate OOF artifact. See the
[cache implementation and checks](pixel-cache-execution.md).
