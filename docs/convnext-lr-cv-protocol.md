# Matched low-LR ConvNeXt five-fold continuation

Orie authorized this continuation on **2026-12-10** after the completed
[two-model fold-0 follow-up](results/2026-12-10-convnext-lr-followup.md).
The family is `convnext-lr-fivefold-v1`, with one training seed **20260903**.
The [frozen specification](../configs/convnext-lr-cv.yaml) retains the earlier
fold-0 results unchanged and adds exactly **eight training jobs**.

**Completed 2026-12-10, 09:01:48 UTC:** eight new jobs finished, two folds
were reused, and the controller exited normally. Pooled OOF MAE is **2.8154**
for DINOv3 and **3.0250** for ImageNet. All 13 cloud runs are finished; 126
restored payload checksums match. See the [final report](results/2026-12-10-convnext-lr-fivefold.md)
for verified results, age tradeoffs and interpretation.

## Question and controls

Compare **ConvNeXt-Tiny DINOv3 and ImageNet** across the same five verified
development folds under the already tested low-LR recipe. The intended factor
between models is backbone/pretraining identity, including the recorded timm
and torchvision adapters. No model receives per-fold tuning or a new seed.

| Control | Frozen rule |
| :-- | :-- |
| Population | 1,727 CLEAN V3 development images; historical holdout excluded |
| Folds | Existing grouped assignments, no re-splitting; validation counts 345 / 348 / 343 / 346 / 345 |
| Seed | Training seed 20260903 in every model/fold; existing epoch/worker RNG derivations |
| Pretraining | Same pinned official weights, revisions and adapters as the completed runs |
| Head / target | Native pooled features → external LN → dropout 0.2 → zero-initialized linear; age standardized from that fold's training rows only, ddof 1 |
| Loss | Raw-age Huber delta 5 divided by training-age std², equivalent to the existing standardized Huber objective |
| Inputs | RGB 256 H × 512 W; ImageNet normalization; same mild baseline augmentation and verified pixel cache |
| Optimizer | Same two-group AdamW: backbone LR 3e-5, external head LR 2e-4, weight decay 1e-4 on all parameters, clip norm 5 |
| Schedule | Cosine 20 epochs, absolute floor 1e-6 in both groups; ratio changes during annealing |
| Selection | Best validation MAE, improvement >1e-4, patience 5, max 20 epochs |
| Execution | Physical batch 16, two workers, AMP, no accumulation/LDS; CPU threads 4, CUDA allocator cap 20%; one GPU training child at a time |

This compares two pretrained backbones **within the low-LR recipe**. The
paired intervention from backbone LR 2e-4 to 3e-5 was tested only on fold 0.
No standardized-head, equal-LR fold-1–4 controls are trained in this budget;
the new full OOF comparison does not establish an isolated five-fold LR effect.
The earlier native-head/common-LR OOF ranking is a separate family and remains
unchanged. The old fold-0 LR controls are motivating evidence, not matched
validation controls for different folds.

## Reuse, source checks and launch

**Launched 2026-12-10 at 07:49:30 UTC:** controller PID/session 1930429;
DINOv3 fold-1 W&B run
[bd70cdf6](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/bd70cdf6)
passed its first epoch and checkpoint upload. See the
[launch snapshot](results/2026-12-10-convnext-lr-fivefold-launch.md) and use
the local status command below for current progress.

| Model | Immutable reused fold 0 | New training folds |
| :-- | :-- | :-- |
| DINOv3 | [9b44322d](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/9b44322d), MAE 2.5871 | 1, 2, 3, 4 |
| ImageNet | [a36f8639](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/a36f8639), MAE 3.0140 | 1, 2, 3, 4 |

The training implementation is **byte-identical** to the completed low-LR
trainer. Its existing batch-16 runtime and optimizer parity preflight remains
valid; no extra GPU preflight fitting is needed. New code resolves the remaining
fold configs, validates arbitrary fold membership and training-only target
statistics, controls the queue, and aggregates OOF predictions.

Before launch, the read-only reuse audit revalidates both completed model
bundles, all 20 restored payload checksums, source/data/environment/weight
identities and unchanged fitting fields across all ten resolved configs. Its
report is pinned in the new spec. Original 22-file study guards and the seven
follow-up source guards continue to apply. All new controller/config/aggregation
sources are separately pinned. Commit the finalized spec before scientific
training. No old config, manifest, run or notebook is rewritten.

**Reuse verified:** the read-only audit from clean source `68fee79` passed
for both completed folds and all ten resolved configs. The [pinned report](../configs/convnext-lr-cv-reuse.json)
retains both original MAEs (2.5871 / 3.0140), rehashes all 20 restored model
payloads and both pretrained files, and confirms unchanged fitting fields.
All **84 tests passed**, including arbitrary-fold validation, rejection of
validation-label target standardization, and complete synthetic OOF/summary
publication with correct model metadata. No new GPU fitting was performed by
this reuse audit.

```bash
# Historical launch command; this completed study refuses duplicate execution.
.venv/bin/python scripts/launch_convnext_lr_cv.py
# Read-only status; confirms completion without starting another run.
.venv/bin/python scripts/status_convnext_lr_cv.py
```

The queue revalidates/reuses DINOv3 fold 0, then runs folds 1–4 sequentially
and publishes that model's OOF artifact. It repeats this for ImageNet, then
publishes the complete comparison. A PID/start-tick receipt, Linux session,
launch/controller locks, clean-Git check and source guards prevent accidental
duplicates or source drift. A child entry point rejects training fold 0.
Incomplete jobs are preserved and stop execution; there is no automatic
retraining, recipe rescue or fold dropping. On a reviewed restart, completed
jobs and OOF artifacts are revalidated before reuse; partial aggregation
requires explicit inspection.

## Outputs and automatic completion

Every new fold starts online W&B tracking before fitting and records its full
config, Git state, environment, source/weight/data/split identities, fold-specific
target statistics, optimizer groups, epoch metrics/updates/AMP skips, best/last
checkpoints, predictions, subgroup metrics and SHA-256 manifest. The same-recipe
fold-0 artifact is lineage for subsequent folds, explicitly not a matched
validation control. Patient-level files and checkpoints stay outside Git;
radiographs are never uploaded to W&B.

Each completed model bundle is downloaded and all payload hashes verified
before the next job. OOF aggregation requires exactly one prediction for each
of the 1,727 frozen development IDs, exact labels and fold membership, and no
group crossing folds. Each model gets pooled metrics, fold summaries, age/source
subgroups, a training-only median dummy and full input-run lineage. Both OOF
artifacts and the final comparison artifact also receive cloud restore checks.

The final comparison reports MAE, RMSE, R², bias, macro MAE, within-1/2/5-year
rates, 45+ macro MAE and the separately defined historical 30+ macro MAE. A
paired near-duplicate-group bootstrap uses **1,000 draws** with analysis RNG
20260903; these are conditional intervals on fitted predictions, not new
training seeds or seed-robustness evidence. Residual and absolute-error
correlations are descriptive inputs for a later ensemble decision.

```text
runs/convnext-lr-fivefold-v1/                     [ignored]
├── launch.json / protocol.json / status.json
├── controller.log / logs/
├── jobs/lower-lr-<model>-f<1..4>/
├── aggregates/<model>/                          Five-fold OOF bundles
└── aggregate/                                  Final matched comparison
artifacts/restored/<run-id>/                     Verified cloud copies [ignored]
```

## Interpretation and scope boundary

This recipe was motivated by earlier development results, including fold 0.
Five-fold completion supplies a broader development estimate; it does not turn
the study into an independent confirmatory test. Validation labels select
checkpoints, five folds are not five training-seed replicas, and a single
training seed does not establish robustness. Report all folds, including any
unfavorable or constant-output results. The historical holdout remains excluded.

This authorization covers **eight new fold jobs**, two reused folds, two model
OOF aggregations and the final comparison/backup. Stage 08A's fixed 50/50 blend,
learned fusion, further rescue recipes and multi-seed work are subsequent,
separately specified tasks; none launches automatically here.
