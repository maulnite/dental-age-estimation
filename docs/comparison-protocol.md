# Common server comparison protocol

**Decision, 2026-12-07:** Orie authorized harmonizing the new server
experiments so methods can be compared under a shared protocol. Historical
notebooks guide method implementation; their exact seeds and training recipes
are no longer the default target for new runs. Their original files, results,
and provenance remain preserved. Different historical seeds or splits are not
by themselves evidence of an error; they identify different experiments.

The active policy is **`server-harmonized-v2`**, recorded in
[comparison-policy.yaml](../configs/comparison-policy.yaml). It builds on the
[completed five-fold baseline](results/2026-12-07-baseline-fivefold.md).
The policy is frozen; future model adapters and their runtime validation still
need implementation. The policy YAML is not a training CLI configuration and
does not change existing run records or launch training.

**Single-seed decision, 2026-12-07:** all initial exploratory experiments,
including backbone fine-tuning, screening, diagnostics, and five-fold CV, use
only training seed **20260903**. Multi-seed is deferred to a later fine-tuning
robustness phase. Version 2 also records the expanded six-candidate backbone
scope. The previous [version 1 policy](../configs/policy-archive/server-harmonized-v1.yaml)
is preserved byte for byte; baseline configs, data, and completed runs are unchanged.

## Shared backbone comparison

Use the completed baseline recipe as the common starting point:

| Component | Common rule |
| :-- | :-- |
| Population | CLEAN V3 development only; the same 1,727 images |
| Splits | Frozen, historically verified five-fold assignments; no re-splitting |
| Training seed | Only 20260903 in every initial model/fold/diagnostic run |
| Loader randomness | Train generator = seed + epoch; validation generator = seed; same two-worker seeding policy |
| Inputs | RGB panorama, 512 W × 256 H; ImageNet mean/std normalization |
| Augmentation | Existing baseline affine and autocontrast recipe |
| Objective | Huber δ=5; no LDS in the backbone comparison |
| Optimizer | AdamW, common LR 2e−4, weight decay 1e−4 |
| Schedule | Cosine schedule, maximum 20 epochs, minimum LR 1e−6 |
| Checkpoint | Best validation MAE; improvement >1e−4; patience 5 |
| Batch / precision | Batch 16, two workers, CUDA AMP, gradient clipping at 5 |
| Head | Replace final classifier with a scalar linear output; record native pooling, normalization, and dropout |
| Primary metric | Pooled OOF MAE from complete, matched development predictions |
| Reporting | RMSE, R², bias, macro age-bin MAE, within-1/2/5-year accuracy, source/age breakdown, explicit 30+ and 45+ tail metrics |
| Provenance | Policy/config/source/data/environment/weight hashes, seed, fold, checkpoints, predictions, and W&B lineage |

In this family, the intended treatment is the **backbone and pretraining
identity**. No per-model learning-rate search, hidden resolution changes,
extra epochs, or per-fold recipe tuning is part of this comparison.
Pin every pretrained checkpoint's source/revision and checksum. Model adapters
must verify preprocessing and feature/head behavior rather than silently using
a library's default crop, resize, or normalization. Any required incompatible
preprocessing must be declared before training as a separate comparison.

This measures performance under one common fine-tuning recipe. It does not
establish each model's best attainable performance. Comparing EfficientNet
with ConvNeXt also changes architecture, so a difference cannot be attributed
solely to pretraining. The two ConvNeXt variants provide the closer
pretraining comparison, with any adapter or checkpoint differences disclosed.

An equal maximum epoch budget is not equal compute: models have different
costs and may stop at different epochs. Report selected/completed epochs,
optimizer updates, AMP skips, parameters, and measured time. If a model cannot
fit the common batch size, resolve that constraint before its scientific run;
do not silently change its batch size or call gradient accumulation fully
equivalent to the original batch behavior.

## Reuse the completed baseline

EfficientNet-B0 already completed five folds under this common recipe. Its OOF
run `7i7qdddo` remains the baseline candidate; no repeat is needed merely to
match the old 07B learning rates, 15-epoch budget, or stopping rule.

Before including it in the new family table, validate its five resolved configs,
manifest, metric definitions, library versions, weight identity, and input and
training computation against the new adapters. Link the original artifacts
without editing them. A tracking-only or verified pixel-equivalent loader
change can reuse the baseline. A scientific change to the common recipe
requires a new protocol version and matched baseline runs; it cannot be
retrospectively labelled equivalent. See the existing
[source proof](baseline-source-verification.json) and
[cache audit](pixel-cache-execution.md).

## Factors that legitimately differ

Standardization applies within a stated comparison. It must not remove the
intervention the experiment is meant to test:

| Family | Declared changed factor | Matched control |
| :-- | :-- | :-- |
| Backbone / pretraining | Feature extractor and initial weights | Common data, input, optimization, and selection recipe |
| LDS / loss | Sampling or loss rule | Same backbone, split, seed, and remaining recipe |
| Anatomy / border / masking | Input view or mask | Same cohort and matched training settings |
| Dual-view | Second view and fusion architecture | Fixed view definition and matched single-view controls |
| Cross-site | Source/target training and evaluation roles | Same direction, target cohort, and label-access policy across compared methods |
| Ensemble / gating | Fixed blend or cross-fitted fusion | The same aligned base OOF inputs and scoring rows |

Freeze each family's factor list, controls, population, budget, and selection
rule before training. Keep cross-site scores separate from mixed-site OOF;
their training populations differ. When testing several losses, input views,
or sampling rules, change one factor at a time or explicitly specify a
factorial design. A separately tuned recipe belongs in a separate family with
a declared, matched search budget, rather than the common-recipe ranking.

Fixed blends must be declared as fixed. Learned ensemble weights and gates
must be fitted without their scored rows, using a documented cross-fitting
scheme. Hyperparameter selection on those same predictions remains development
selection and must be reported as such.

## Seeds and interpretation

Every initial stage uses one training seed, **20260903**, across methods.
This applies even though the backbone training itself is technically
fine-tuning: the deferred multi-seed phase means later optimization/robustness
work on selected methods and matched controls, not the current exploratory
fine-tuning jobs. Do not launch a seed sweep or a second-seed diagnostic in
this phase. A technical retry retains the same experimental training seed.

The same seed does not guarantee equal numerical behavior across architectures,
devices, or library versions, and five folds are not five independent seed
replicates. Keep initialization, loader/augmentation seeding, deterministic
settings, and runtime provenance explicit. Do not select a seed because it
produces a better score or drop an unfavorable fold.

One seed means one base training seed, not constant random augmentation at
every epoch. Keep the existing epoch/worker-derived seeds and frozen split
seeds; these are reproducible RNG streams, not additional experimental
replicates. In particular, do not rebuild splits when later adding training seeds.

Seeds **20260904 and 20260905** remain reserved for a later, separately
specified fine-tuning robustness comparison. They are not an active initial
run list. Freeze that later protocol, candidates, matched controls, folds, and
budget before execution. Apply the same training-seed set to every method and
baseline in its claimed comparison; do not compare a three-seed method average
against a one-seed control. Extra seeds are not launched automatically.
Report all seeds and paired fold/seed differences; small single-seed
improvements remain provisional. Failed runs and any technical retries retain
their provenance and an explicit reason.

Checkpoint selection still uses each validation fold's labels. All common
OOF results remain **validation-selected development estimates**. The
historical holdout was already evaluated in Notebook 06 and stays excluded
from this phase. Recovered Kaggle scores remain historical context, not rows
in the controlled server ranking or evidence of a causal improvement.

## Next implementation milestone

Orie requested the **complete backbone study**, 07A → 07A.1 → 07B, rather
than jumping directly to the three historical finalists. The
[backbone study plan](backbone-study-plan.md) now specifies:

1. Policy validation, six model adapters, checkpoint identities, bounded smoke
   checks, and baseline reuse checks before scientific training.
2. Six frozen-feature probes, then the six-model five-fold native-head
   comparison at seed 20260903, with eligible existing baseline runs reused.
   Fold-0 screening is a summary of these same jobs, not a separate training batch.
3. A separate, four-model controlled head/target diagnostic at that same seed,
   matching 07A.1's coverage without mixing its changed regression setup into
   the primary ranking. Its native-head controls come from the five-fold runs.
4. Aggregate the results and complete backup/restore checks. The current plan
   needs 25 new primary fold jobs plus four diagnostic jobs if reuse checks pass;
   multi-seed fine-tuning robustness is deferred.

The plan is proposed and no new training has started. Domain adaptation,
anatomy ablations, dual-view, gating, and ensemble work are outside its scope;
they remain later, separately specified research families.

Exact historical-recipe replay remains available as an explicitly named
fidelity audit when it answers a concrete question. It is no longer a
prerequisite for the shared server comparison.
