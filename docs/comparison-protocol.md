# Common server comparison protocol

**Decision, 2026-12-07:** Orie authorized harmonizing the new server
experiments so methods can be compared under a shared protocol. Historical
notebooks guide method implementation; their exact seeds and training recipes
are no longer the default target for new runs. Their original files, results,
and provenance remain preserved. Different historical seeds or splits are not
by themselves evidence of an error; they identify different experiments.

The policy is **`server-harmonized-v1`**, recorded in
[comparison-policy.yaml](../configs/comparison-policy.yaml). It builds on the
[completed five-fold baseline](results/2026-12-07-baseline-fivefold.md).
The policy is frozen; future model adapters and their runtime validation still
need implementation. The policy YAML is not a training CLI configuration and
does not change existing run records or launch training.

## Shared backbone comparison

Use the completed baseline recipe as the common starting point:

| Component | Common rule |
| :-- | :-- |
| Population | CLEAN V3 development only; the same 1,727 images |
| Splits | Frozen, historically verified five-fold assignments; no re-splitting |
| Training seed | 20260903 in every fold and every primary model run |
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

The primary pass uses one seed across methods to limit unnecessary training.
The same seed does not guarantee equal numerical behavior across architectures,
devices, or library versions, and five folds are not five independent seed
replicates. Keep initialization, loader/augmentation seeding, deterministic
settings, and runtime provenance explicit. Do not select a seed because it
produces a better score or drop an unfavorable fold.

For a later robustness comparison, the additional predeclared training seeds
are **20260904 and 20260905**, with splits unchanged. Apply that same seed set
to every method and baseline in the claimed comparison; do not compare a
three-seed method average against a one-seed control. These extra runs are not
launched automatically. Report all seeds and paired fold/seed differences;
small single-seed improvements remain provisional. Failed runs and any
technical retries retain their provenance and an explicit reason.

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
2. Six frozen-feature probes and native-head fine-tuning screening on a shared
   fold with two matched training seeds.
3. A separate, four-model controlled head/target diagnostic, matching 07A.1's
   coverage without mixing its changed regression setup into the primary ranking.
4. Five-fold native-head comparison of all six candidates, reusing eligible
   completed/screening runs. Expanded family specifications will version this
   model registry while preserving the common controls above.

The plan is proposed and no new training has started. Domain adaptation,
anatomy ablations, dual-view, gating, and ensemble work are outside its scope;
they remain later, separately specified research families.

Exact historical-recipe replay remains available as an explicitly named
fidelity audit when it answers a concrete question. It is no longer a
prerequisite for the shared server comparison.
