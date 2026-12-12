# IIUM source-only lower-LR intervention

Authorized 2026-12-12 after the [saved-checkpoint audit](results/2026-12-12-cross-site-collapse-audit.md).
The IIUM-only model remains nearly constant with FP32 inference; variation
has already contracted in its late backbone. A smaller fine-tuning step is
a hypothesis to test. Neither the audit nor this design establishes its cause.

**Exactly one new scientific training job**, seed **20260903**, source-only
IIUM → FKG UB. The failed IIUM run `gjk9bhnb` is reused as the control. Its
configuration, original checkpoints, predictions and restored bundle stay
unchanged. This is an exploratory follow-up to a failed development run.

## Registered factor and fixed controls

| Component | Completed control | New intervention |
| :-- | :-- | :-- |
| Backbone initial LR | 3e-5 | **3e-6** |
| Head initial LR | 2e-4 | 2e-4 |
| Initialization | Original external pretrained DINOv3; zero age head | Identical restart |
| Train / source validation / target | IIUM 1,074 / IIUM 270 / FKG UB 75 | Same rows, order and groups |
| Architecture / views | Shared dual-view ConvNeXt-Tiny, 320×640 | Identical |
| Loss / sampling | Huber δ5 / source-training age SD²; uniform | Identical |
| Optimizer | AdamW, decay 1e-4, clip 5 | Identical |
| Schedule / selection | Cosine floor 1e-6, max 20 epochs, patience 5, source MAE | Identical |
| Batch / precision | Physical 16, AMP scale 65,536 | Identical |
| RNG | Seed 20260903, train loader seed+epoch, workers unchanged | Identical |

The cosine backbone trajectory changes as the consequence of its initial LR;
the floor, duration and head trajectory stay fixed. No warm-start from the
collapsed model, frozen backbone, new loss, warm-up, seed sweep or LR grid.
The **original trainer is reused byte for byte**. A recursive comparison of
all scientific config sections must show exactly one differing leaf:
`training.backbone_learning_rate`. Only run identity, tracking group and
research provenance fields may otherwise differ.

Spec: [`iium-lr-repair.yaml`](../configs/iium-lr-repair.yaml). It pins the
source-only parent protocol/proof, collapse-audit proof, original/restored
IIUM control, environment through the parent, and all new source files.

## Selection, diagnostics and interpretation

Source-validation MAE alone selects checkpoints, with improvement >1e-4
and first-tie retention. Training receives no target-frame argument.
After immutable source selection, score/replay the selected state on the
same **previously evaluated 75 FKG fold-0 images**, regardless of recovery.
These target labels cannot select checkpoints, thresholds or another LR.
The historical 288-image holdout remains excluded. Earlier mixed-site
architecture selection and repeated development follow-up prevent a pristine
target-independent or confirmatory generalization claim.

The single **primary exploratory comparison** is source-validation MAE,
new model minus saved control. Source macro MAE and target MAE/macro MAE
are secondary. Use 1,000 paired whole-group bootstrap draws, seed 20260903;
macro draws must retain all observed bins, with ≥950 valid draws. Intervals
are conditional on saved/selected models and this adaptive research history;
they omit training/seed/selection uncertainty and are unadjusted.

Report source prediction SD at every epoch. At the selected checkpoint,
predeclared **descriptive source-recovery criteria** require both:

- Prediction SD **≥1.0 year** across source validation.
- MAE **≥0.5 years better** than the source-training median predictor.

These guards assess meaningful variation and accuracy together. They do not
alter selection/early stopping, suppress failed runs, authorize full CV or
prove a causal mechanism. Report failure if either guard fails. No automatic
second intervention or additional training seed follows any outcome.

## Validation, resources and execution

Test the single-factor restriction, forbidden protocol changes, source-only
recovery guards and paired group intervals against independent row-resampling
code. Exercise final checkpoint/epoch verification against the existing
six-epoch control. Run the complete test suite before GPU work.

Technical preflight uses **IIUM training rows only**, batches 2 then 16,
requiring two successful updates each, correct initial source-mean output,
the original backbone fingerprint/source statistics, finite weights, changed
backbone/head groups and bitwise serialized replay. These technical weights
are discarded; no validation or target scoring. Upload/restore three numeric
payloads and pin the preflight proof before scientific launch.

Use `.venv`, four CPU threads, two workers, one GPU process, allocator cap .2,
and ≥12 GiB free GPU memory. The detached controller refuses duplicate output,
keeps process identities and durable logs, backs up each improved checkpoint,
and automatically restores/verifies model and comparative-summary bundles.
First-epoch health is a startup witness; final recovery remains undecided.

```bash
.venv/bin/python scripts/iium_lr_repair.py preflight
# Pin restored evidence, commit/push, then launch once:
.venv/bin/python scripts/iium_lr_repair.py launch
.venv/bin/python scripts/iium_lr_repair.py status
```

Outputs: `runs/iium-lr-repair-v1/`; W&B group `iium-lr-repair-v1` in the same
private workspace. Preserve epoch predictions, best/last resumable states,
config/Git/environment/manifest/pretrained/split hashes and artifact checksums.
No radiographs are uploaded or patient-level artifacts committed to Git.
Final independent CPU verification checks metadata, all epoch metrics and
source-only selection, LR trajectories, checkpoint counters/buffers,
source/target/common-bin/subgroup metrics, paired intervals, recovery guards,
restored payloads and finished cloud states. No later training starts itself.
