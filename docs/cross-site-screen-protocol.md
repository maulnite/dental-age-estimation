# Bidirectional source-only cross-site screen

The selected dual-view architecture has been evaluated mainly with mixed-site
training. After the [completed guarded tail screen](results/2026-12-12-tail-screen.md),
the next question is whether it transfers when our fine-tuning uses **only
one institution**. This is a separate, bounded family inspired by Notebook 03.
Specification: [`cross-site-screen.yaml`](../configs/cross-site-screen.yaml).

Exactly **two jobs**, seed **20260903**, one existing held development fold.
This does not start a six-view historical suite, full CV, domain adaptation,
hyperparameter search or additional training seeds.

## Populations and label access

| Direction | Train: source folds 1–4 | Select: source fold 0 | Evaluate: target fold 0 |
| :-- | --: | --: | --: |
| FKG UB → IIUM | 308 FKG UB | 75 FKG UB | 270 IIUM |
| IIUM → FKG UB | 1,074 IIUM | 270 IIUM | 75 FKG UB |

Use the unchanged 1,727-image development manifest and near-duplicate groups.
Check all three partitions are pairwise group-disjoint. Other target folds
are unused by that direction. The historical 288-image holdout is excluded.

`train_source` accepts only the source train and source validation frames.
Mean/std (ddof=1), median baseline, augmentation, optimization, early stopping
and checkpoint selection use source rows only. The target data loader is
created only after training returns an immutable selection record and selected
checkpoint hash. Target inference then runs; serialized-model replay checks
that same fixed checkpoint, without further fitting or selection. Store
selection and target-inference timestamps and verify checkpoint immutability.

An aggregate age-support audit describes both sites before training. Target
ages are allowed for these predeclared descriptive counts, not for model
normalization, training, sampling, stopping or hyperparameter choice. Tests
perturb target labels and check source frames/statistics are unchanged; a
CPU toy execution verifies source-only stopping and checkpointing.

The model architecture/preprocessing was already selected with mixed-site
development results. Both institutions have been used in earlier research.
Thus this is **exploratory source-only transfer screening conditional on the
chosen pipeline**, not a pristine external test or fully target-independent
pipeline selection claim. Frozen development folds are not seed replicates.

## Matched recipe and initialization

Both directions start from the **original pinned external DINOv3 pretrained
weights**, never a checkpoint fine-tuned on mixed FKG/IIUM images. This avoids
carrying target-site training exposure into the new source-only models.
The previous dual-view config is an architecture/recipe reference only.
The preflight must prove identical initial backbone fingerprints across both
directions and zero regression heads predicting their source-training means.

| Component | Choice in both directions |
| :-- | :-- |
| Model | Shared DINOv3 ConvNeXt-Tiny; global/local dual-view 320×640 |
| Fusion/head | Global, local, absolute feature difference → LayerNorm → Dropout(0.2) → scalar; zero final head |
| Preprocessing | Existing label-free geometry and synchronized baseline augmentation; ImageNet normalization |
| Target standardization | Mean and sample SD from source training rows only |
| Loss | Mean raw-age Huber δ=5 divided by source-training SD² |
| Optimizer | AdamW, backbone LR 3e−5, head LR 2e−4, weight decay 1e−4 |
| Schedule | Cosine to 1e−6; maximum 20 epochs, patience 5 |
| Selection | Source validation MAE improvement >1e−4; retain first tie |
| Sampling | Uniform source training, no LDS or tail specialization |
| Batch / precision | Physical batch 16, AMP initial scale 65,536, clip norm 5 |
| Randomness | Seed 20260903; train generator seed+epoch, source-validation generator seed; deterministic kernels |
| Resources | One GPU process, four CPU threads, two loader workers, 20% allocator cap, ≥12 GiB free |

Population/direction is the intended factor. Training size and age distribution
differ as consequences and are reported. Do not attribute asymmetry solely
to institution/scanner or call source-versus-target error a causal domain effect.
Poor but valid outcomes stay in the report; there is no target-dependent rescue.

## Baselines, metrics and intervals

The deployable prior baseline is the **median age of source training rows**.
It never uses the target median. Report source-validation and target model/
baseline MAE, RMSE, bias, R², macro MAE, prediction SD, within-1/2/5 years,
and both the 45+ and historical 30+ tail definitions. Report each observed
age bin, its sample count, and how many target ages lie outside the source
training range.

The two direction-specific **co-primary exploratory comparisons** are target
macro MAE minus the source-median macro MAE. Also report the target overall
MAE difference and absolute model intervals. Use 1,000 paired whole-group
bootstrap draws, seed 20260903, resampling the exact target rows. Macro MAE
averages the age bins observed in that target subset; discard draws missing
an observed bin and require ≥950 valid draws. Both direction comparisons and
all secondary intervals are unadjusted; make no confirmatory family-wide
significance claim. These conditional intervals omit training, model-selection,
pipeline-selection and seed uncertainty.

Age-bin coverage differs: FKG fold 0 has no 60+ cases. In addition to all-row
metrics, report source-validation/target metrics on the **same observed bin
set present in source training, source validation and target**. This is a
descriptive common-bin comparison, not exact age matching or a causal control.
Do not compare these scores to mixed-site full OOF as if training populations
were matched, and do not select the best direction from its target score.

## Historical deviations

Notebook 03 used EfficientNet-B0 and three views (six runs), a different inner
train/validation split and the entire opposite-site development population.
Here the bounded screen uses the selected dual-view DINOv3 architecture,
the established fold-0 protocol, and only held fold-0 target images. Shared
server controls replace historical recipe details. The original notebook,
completed results/configs and historical artifacts remain unchanged. This is
a reproduction of the research question under explicit new controls, not an
exact historical numerical replay.

## Preflight, backup and execution

Freeze source/configuration and pass the full test suite before GPU work.
Run physical batches 2/8/16 for both source populations; require two real
updates each, changed backbone/head parameters, finite weights, zero-head
source-mean prediction and bitwise serialized prediction replay. Preflight
uses training images only, discards technical weights, performs no target
inference or candidate ranking, and uploads numeric proof/audit/config only.
Restore its three-payload bundle and pin the evidence before training.

```bash
.venv/bin/python scripts/preflight_cross_site.py
# Pin the restored proof, commit/push, then launch once:
.venv/bin/python scripts/launch_cross_site.py
.venv/bin/python scripts/status_cross_site.py
```

The detached controller runs the two directions sequentially and stops on
errors, preserving partial outputs. Each improved source checkpoint is
synchronously backed up; the first checkpoint contains model, optimizer,
scheduler, AMP scaler and RNG states. Preserve every source epoch's predictions,
the final best/last checkpoints, source/target predictions, splits, metrics,
configuration, Git/environment/data/pretrained/source hashes and checksums.
No radiographs are uploaded or committed. Individual numeric predictions and
checkpoints stay in ignored runs and the private W&B artifact store.

After each direction, restore its 15-payload bundle. Aggregate an eight-payload
summary and independently verify membership, source-only statistics, all epoch
metrics, stopping/selection, checkpoint metadata/buffers, serialization replay,
target/subgroup/common-bin metrics, intervals and cloud checksums. The final
proof is `runs/stage03-cross-site-dualview-v1/verification.json`. No follow-up
training starts automatically from the target results.
