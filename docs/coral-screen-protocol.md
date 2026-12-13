# Stage 04 — bounded CORAL UDA screen

One exploratory IIUM → FKG UB job, training seed **20260903**. The authorized
next Notebook-04 branch adds CORAL **on top of style augmentation**. The primary
control is completed style run `8hxdeato`; raw run `vvse0sii` is a secondary
reference. Normalization is not combined. This is a harmonized method study,
not an exact reproduction of the Kaggle recipe.

## Populations and access

| Role | Site / frozen fold | Images | Groups | Age access |
| :-- | :-- | --: | --: | :-- |
| Supervised training | IIUM / 1–4 | 1,074 | 1,060 | Training loss and source statistics |
| Selection | IIUM / 0 | 270 | 266 | MAE selects checkpoints |
| Unlabeled adaptation | FKG UB / 1–4 | 308 | 307 | None in training |
| Evaluation | FKG UB / 0 | 75 | 75 | Only after immutable source selection |

All four memberships are group-disjoint. Adaptation is physically reduced to
`sample_id,image_path,group_id`; its dataset rejects additional columns and
returns no ages. Target age perturbation leaves adaptation tensors unchanged.
Existing folds were historically age-stratified; this does not imply labels
were never involved in dataset construction. FKG evaluation is previously
examined development data, not a fresh test. Historical holdout remains closed.

## Frozen treatment and matched controls

Restart original pinned external DINOv3 ConvNeXt-Tiny weights and a zero head.
Retain source style, raw geometry/global-local views at 320×640, source batch16,
source workers2, source-only mean/std, standardized Huber δ5, AdamW backbone
LR3e-6/head2e-4, weight decay1e-4, AMP initial scale65536, clipping5, cosine20
floor1e-6, source-MAE min_delta1e-4/patience5. Maximum20 epochs; no search,
additional seeds, DANN, normalization combination or automatic full CV.

A hook captures the two original source backbone outputs without recomputing
source predictions. Run the same backbone on two target views, bypassing the
age head. For each native 768-dimensional view, use unbiased covariance
`C(X)=(X-mean(X))ᵀ(X-mean(X))/(n-1)` and
`L_view=||C(source)-C(target)||²_F/(4d²)`. Compute explicitly in FP32 outside
AMP and average the global/local penalties. Backpropagate both feature branches.
The fixed objective is **standardized source Huber + 0.10 × raw-feature CORAL**.
No feature standardization, projection or target-age statistics are fitted.

The historical notebook used raw-age Huber, one EfficientNet view, batch24,
15 epochs and a separate target half split. Here coefficient0.10 is retained
but source Huber is divided by source-age std²; relative loss scale therefore
differs from historical training. Preflight records actual component ratios,
without choosing a coefficient from target scores. The dual-view reduction,
current target partition, target batch8 and target RNG isolation are explicit
deviations. A negative result still reports this fixed recipe unchanged.

Target batch8 keeps the source batch16 and A100 allocator cap20% unchanged.
Target workers0 keeps total workers at2. Each source epoch has68 steps; a
shuffled target iterator cycles after39 batches, giving540 target exposures,
all308 distinct images, one restart. Last source/target batches have2/4 rows,
so every covariance has n≥2. Both sites receive the registered style package.
Independent epoch-derived target loader/CPU/CUDA streams use seed offsets
40000/50000/60000; these are derived streams, not training replicas.

No BatchNorm or backbone buffers are allowed. The technical zero-weight branch
exercises target loading/forward without altering source model/optimizer/scaler
or CPU/CUDA RNG state. A100 preflight requires bitwise equality with the original
style path at source batches2/16, two successful updates each. It also requires
nonzero-weight backbone changes, independent NumPy covariance/gradient checks,
finite updates and serialized replay. This equivalence permits reusing the
completed style control rather than spending a second full control run. A
failed parity check blocks scientific launch and is preserved.

## Selection, inference and reporting

Only270 source-validation labels select a checkpoint. No target-evaluation
loader is created until `selection.json` freezes the checkpoint checksum.
Repeat serialized target inference and require bitwise equal predictions and
an unchanged checkpoint checksum. Unlabeled adaptation features can affect
training; target labels and evaluation images cannot.

Primary contrast: **CORAL minus style target macro age-bin MAE**. Seven secondary
contrasts: source MAE/macro MAE and target MAE versus style; all four versus raw.
Raw additionally differs in style, so that is a package reference, not a pure
CORAL ablation. Use1,000 paired whole-group bootstrap draws, seed20260903,
conditional95% intervals, no multiplicity adjustment or confirmatory claim.
Report all methods and source/tail/bias tradeoffs; no automatic promotion.

Private model bundle has18 payloads: the previous15 plus the three-column
adaptation manifest, adaptation audit and per-step CORAL/exposure log. Preserve
component losses, source/target membership, AMP steps, target RNG state in both
checkpoints, initialization/statistics/environment/data/Git/code hashes. No
radiographs go to W&B, and no patient-level files go to Git. The detached
controller restores the model/summary from W&B and independently reconstructs
all epochs, source selection, covariance-loss arithmetic, exposures and eight
intervals on CPU. Direct final inventory is56 payloads across five runs
(style15 + raw15 + CORAL18 + preflight4 + summary4; checksum manifests excluded).

## Commands

From project root with clean committed sources:

```bash
.venv/bin/python scripts/coral_screen.py preflight
# Pin the restored preflight proof in configs/coral-screen.yaml, commit and push.
.venv/bin/python scripts/coral_screen.py launch
.venv/bin/python scripts/coral_screen.py status
```

The launch receipt, PID/start-time identity, logs and atomic status are durable.
One detached job runs; subsequent checks inspect it without launching a replica.
