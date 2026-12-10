# Complete backbone study plan

**Scope:** Notebook **07A → 07A.1 → 07B**, following Orie's request on
2026-12-07 to repeat the complete backbone study rather than only the three
historical finalists. Domain adaptation, anatomy ablations, dual-view, gating,
and ensembles are outside this plan. Implementation and real-batch GPU
preflight are complete. The [execution guide](backbone-execution.md) documents
the frozen specification, background launcher, status checks, and recovery.
The full queue completed on 2026-12-07; see the [final report](results/2026-12-07-backbone-study.md) and experiment ledger.

**Updated control:** Orie specified a single training seed, **20260903**, for
all initial experiments. Multi-seed is reserved for later fine-tuning
robustness. The earlier two-seed screening/diagnostic proposal is superseded;
the current remaining budget is **29 new fine-tuning jobs**, conditional on
baseline reuse. Fold-0 screening uses the main CV jobs and has no separate
training batch.

Use the controls in [server-harmonized-v2](comparison-protocol.md). Preserve
the completed [EfficientNet-B0 baseline](results/2026-12-07-baseline-fivefold.md)
and historical notebooks. Resolved configs, source/weight hashes, and runtime
validation are frozen in `configs/backbone-study.yaml` and its referenced
preflight and pretrained manifests.
The active policy records all six candidates and the initial single-seed rule.
Its archived version 1 preserves the earlier policy. New family specifications
will inherit the active common controls and explicitly declare diagnostic changes.

## Model coverage

| Candidate | Original coverage | Planned server coverage |
| :-- | :-- | :-- |
| EfficientNet-B0, ImageNet | 07A screening; 07A.1 probe and controlled fine-tuning; 07B five-fold | All corresponding stages; validate reuse of existing native-head baseline |
| ResNet-50, ImageNet | 07A screening; 07A.1 probe | Probe, common-recipe screening, and five-fold native-head comparison |
| DenseNet-121, ImageNet | 07A screening; 07A.1 probe | Probe, common-recipe screening, and five-fold native-head comparison |
| ConvNeXt-Tiny, ImageNet | 07A screening; 07A.1 probe and controlled fine-tuning; 07B five-fold | All corresponding stages |
| ViT-S/16, DINOv3 | 07A screening; 07A.1 probe and controlled fine-tuning | Probe, common-recipe screening, controlled-head diagnostic, and five-fold native-head comparison |
| ConvNeXt-Tiny, DINOv3 | 07A screening; 07A.1 probe and controlled fine-tuning; 07B five-fold | All corresponding stages |

The proposed five-fold comparison deliberately includes **all six**. This
extends the historical three-model confirmation and avoids carrying forward
old shortlist decisions as if they were new server findings.

## A. Preflight and experiment runner

- Validate the frozen 1,727-image development manifest and five folds;
  historical holdout excluded. Probes, diagnostic comparisons, and the screening
  summary use validation **fold 0** (1,382 train / 345 validation), so eligible
  existing baseline results can be reused. This replaces the older screening
  split and is recorded as a deviation.
- Pin all six pretrained checkpoint identities, source revisions, and file
  hashes. Check library compatibility and feature/scalar-output contracts.
  Verify ViT rectangular-input/position handling at 512 W × 256 H; never
  silently substitute a square crop or different normalization.
- Validate resolved configs against the shared recipe. Smoke-check forward,
  backward, finite predictions/loss, real optimizer updates, checkpoint restore,
  and online W&B before scientific runs. Smoke metrics are excluded from rankings.
- Use one suite runner with separate stage/model/seed/fold jobs, a durable
  queue/status file, per-job logs, artifact lineage, and checksum-based reuse.
  It must inspect completed jobs rather than blindly skip existing directories.
- Run one GPU training process at a time, with the current four CPU threads
  and 20% CUDA allocator cap. An incompatible model stops for diagnosis with
  evidence; poor valid results are retained rather than filtered out.

Keep the project environment when compatible. If a model requires a new
environment or a scientific recipe change, record a separate environment and
validate matched controls. Existing baseline reuse is conditional; a changed
numerical training environment may require rerunning it. No shared package
replacement is part of this plan.

After **A**, the runner interleaves **B → E per model**, then performs
**D → reporting**. Existing EfficientNet folds are verified first; each new
model's probe precedes its five native folds. Section C is a screening
view of fold-0 results from E, which can be generated as those jobs finish;
it does not add jobs or select candidates out of the six-model CV matrix.

## B. Frozen-feature linear probes — six candidates

Extract deterministic pooled features from each pretrained backbone in eval
mode, without backbone updates or random augmentation. Record the actual
pooling/token selection and feature dimension; do not flatten arbitrary token
sequences into a different representation without declaring that choice.

Fit a StandardScaler + Ridge regression probe using only fold-0 training
labels. Select alpha from `[0.01, 0.1, 1, 10, 100, 1000]` with grouped inner CV
inside that training partition. Fit the scaler inside each inner training
split, then refit the chosen pipeline on the full outer training partition.
Evaluate once on outer validation fold 0. This improves on the old generic
RidgeCV setup by explicitly preserving groups and preprocessing boundaries.

Deliver **six probe experiments**, frozen-feature caches, fitted probe/scaler
artifacts, validation predictions, and the complete leaderboard. These caches
stay local or in the private artifact store; no patient-level files enter Git.

## C. Fold-0 screening summary — one seed, no extra training

Use each candidate's seed-**20260903** fold-0 predictions from the native-head
CV runs in section E. There is no separate screening batch, no second seed,
and no duplicate fit. This replaces the old two-seed screening proposal while
keeping an auditable single-fold view of all six candidates.

Use the completed baseline recipe: RGB 512 W × 256 H, common baseline
augmentation/normalization, scalar linear replacement of the final native
classifier, Huber δ=5 in years, AdamW LR 2e−4/WD 1e−4, cosine minimum LR
1e−6, batch 16, maximum 20 epochs, patience 5, MAE selection, and identical
worker seeding/precision rules. Preserve and record native pooling,
normalization, and dropout. No model-specific hidden tuning is allowed.

Deliver **six screening summaries**, age/source metrics, parameter counts,
selected/completed epochs, update/AMP-skip counts, and measured runtime.
Reuse the original EfficientNet fold-0 run only after parity checks. Do not
report cross-seed mean/spread or exclude a candidate from the CV matrix based
on its fold-0 score.

## D. Controlled head/target diagnostic — four candidates × one seed

Repeat the four-model 07A.1 diagnostic coverage: EfficientNet-B0, ImageNet
ConvNeXt-Tiny, DINOv3 ViT-S/16, and DINOv3 ConvNeXt-Tiny, on the same fold-0
partition and only training seed **20260903**. This addresses whether an unfavorable
screening result reflects the native regression setup rather than an absence
of useful pretrained features.

Use a separate family with the declared 07A.1-style intervention bundle:
shared external LayerNorm → Dropout(0.2) → Linear head, zero initialization of
the final head, and training-partition age standardization. Convert predictions
back to years for all evaluation. Compute age mean/std only from training
labels; use Huber delta `5 / training_age_std` in standardized units. Freeze
the exact loss scaling/reduction before running it, since target scaling also
changes optimization. Keep the common learning rate/budget rather than
silently importing the old backbone/head differential learning rates.

Deliver **four diagnostic fine-tuning results**, paired against the matching
native-head fold-0 controls from E (also summarized in C), and compare both
against frozen probes. No second-seed diagnostic or control is scheduled.
This is a **bundle diagnostic**, not proof that one head component or target
scaling alone caused a change. It is reported separately from the primary
native-head ranking; no best-of-two-family score is substituted for a model.

This diagnostic does not automatically launch a second six-model five-fold
matrix. If it motivates a follow-up confirmation, define that separate matched
comparison before training and identify its additional cost explicitly.

## E. Five-fold native-head comparison — all six candidates

Complete only training seed **20260903** over folds 0–4 for **all six
candidates**, under C's unchanged common recipe. There are **30 fold results**
in the full matrix. Reuse the five completed EfficientNet runs after parity
checks; train **25** new model/fold jobs for the other five candidates.

Each model's fold-0 run also supplies the screening summary. It is trained
once and reused, not duplicated. Every validation fold uses the same base
training seed as the existing baseline; fold identity changes, not the
experimental training seed.

Deliver exactly one prediction per development image per model, all best/last
checkpoints, complete fold histories, and model/OOF W&B bundles. Publish pooled
OOF MAE/RMSE/R²/bias/macro/tolerance metrics, explicit 30+ and 45+ tail metrics,
fold differences, age/source tables, residual correlation, and efficiency.
Report grouped paired error resampling as conditional on the fitted predictions;
it does not capture all training or selection uncertainty. The primary
architecture/pretraining comparison and secondary head diagnostic remain
separate tables.

These remain validation-selected development results, since validation labels
select checkpoints and fold-0 screening reuses CV predictions. A five-fold
comparison is not five independent training-seed replicates or an external
test. Initial fine-tuning here is exploratory backbone training. Multi-seed
work belongs to a later, separately specified fine-tuning robustness phase,
with the same seed set for all compared candidates and controls and the split
manifest unchanged. It is outside this initial budget.

## Budget and completion criteria

Assuming the environment/recipe stays compatible and all baseline/parity
checks pass:

| Work | Planned results | New full fine-tuning jobs |
| :-- | --: | --: |
| Frozen probes | 6 probe experiments | 0 |
| Five-fold primary matrix | 6 models × 5 folds × 1 seed = 30 total | 25, after five completed EfficientNet runs are reused |
| Fold-0 screening summary | 6 summaries from the primary matrix | 0 additional |
| Controlled-head diagnostic | 4 models × 1 seed = 4 | 4 |
| **Total remaining initial backbone work** | **30 primary fold results + 4 diagnostics + 6 probes** | **29 new fine-tuning jobs** |

The screening and five-fold counts overlap by design; they are not separate
copies of the same jobs. All initial jobs use seed 20260903. The earlier
39-job proposal with second-seed runs is superseded, not an active queue.
Smoke checks, frozen feature extraction/probe work,
and any justified technical recovery are not counted as full fine-tuning jobs.
There is no honest wall-clock estimate yet: benchmark the actual models on
the shared A100 before estimating runtime. Record any extra required baseline
reruns or follow-up experiments as additions, not hidden retries.

MaxViT-T square-224 diagnostic code exists in 07A, but its saved cells were
not executed. It is an optional new secondary diagnostic, outside this six-model
budget and primary panoramic ranking; do not claim it as a recovered old result.

The backbone study is complete when all required probe, screening, diagnostic,
and five-fold outputs have validated coverage and provenance, private W&B
backup/restore checks pass, and aggregate reports plus per-stage decisions
are committed to GitHub. Original notebooks, historical outputs, baseline
runs, and frozen manifests remain preserved throughout.
