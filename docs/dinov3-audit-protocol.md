# DINOv3 collapse audit protocol

Orie authorized this audit on 2026-12-10 after the completed six-backbone
study. This is a bounded technical diagnosis, with training seed **20260903**.
It preserves the completed study and does not extend its model ranking.

The frozen specification is
[`configs/dinov3-collapse-audit-v2.yaml`](../configs/dinov3-collapse-audit-v2.yaml).
The original study source/config hashes must still validate before execution.
Audit source and configuration are committed before the online W&B run.

## Questions and evidence

1. Are the pinned pretrained files, feature caches and saved checkpoints valid?
   Check SHA-256, shapes, finite values, representation variation, parameter
   changes and saved optimizer update counts.
2. Does the collapse occur only during FP16 output rounding, or is the
   representation already insensitive to the input in FP32? Trace the same
   fixed training images through initial, best and last checkpoints.
3. Are head/backbone gradients connected? Inspect FP32 eval-mode gradients
   without updates. A zero-initialized diagnostic head is expected to block
   backbone gradients on its first update; this is not itself a wiring defect.
4. Can a short matched intervention distinguish backbone drift, learning rate
   and arithmetic precision? Use the bounded canaries below.
5. Which settings differ from the old successful 07B notebook? Record these
   as confounders, rather than claiming one historical difference is causal.

The three audited models are ImageNet ConvNeXt-Tiny (control), DINOv3
ConvNeXt-Tiny, and DINOv3 ViT-S/16. Saved histories and predictions cover
all 15 native folds and the three corresponding fold-0 head/target diagnostics.
Fold-0 initial/best/last state traces cover both native and diagnostic families:
18 state configurations, 36 FP32/AMP forward checks, and 18 gradient checks.
Twelve saved best/last checkpoints receive parameter-drift inspection.

## Bounded training-only canaries

Use 16 deterministic training rows with `cv_fold != 0`, selected round-robin
over source/age-bin strata. All canaries use the same images/labels, baseline
normalization, no random augmentation, physical batch 4, raw-age Huber delta 5,
AdamW weight decay 1e-4, and gradient clipping at 5. There is no scheduler
within these early updates. Start each canary from the same seed/pretrained
state and classifier initialization. At most **32 real updates** and **64
attempts** per canary; total at most **160 in-memory optimizer updates**.

| Canary | Backbone LR | Head LR | Precision |
| :-- | --: | --: | :-- |
| DINOv3 ConvNeXt, shared LR | 2e-4 | 2e-4 | FP16 AMP |
| DINOv3 ConvNeXt, lower backbone LR | 3e-5 | 2e-4 | FP16 AMP |
| DINOv3 ConvNeXt, frozen backbone | 0 | 2e-4 | FP16 AMP |
| DINOv3 ConvNeXt, shared LR | 2e-4 | 2e-4 | FP32 |
| ImageNet ConvNeXt control | 2e-4 | 2e-4 | FP16 AMP |

Record optimizer updates/skips, gradient norms, training loss, FP32 prediction
variation and pooled stage/head feature variation at fixed update counts.
Batch order is indexed by **successful optimizer updates**; AMP overflow skips
retry the same batch, so all arms see the same input sequence at matched real
update counts. Discard canary weights after observation. No canary is scored on validation,
selected for deployment, saved as a model bundle, or mixed into the OOF table.
Four CPU threads and a 20% CUDA allocator cap remain in force. Existing users'
GPU processes are not altered.

## Interpretation and publication

These fixed-image, small-batch canaries are not an exact replay of the
augmented/shuffled training stream and do not establish validation accuracy.
Restored checkpoints locate a failure state; they do not reveal the exact
first failing historical update. A stable 32-update canary does not establish
that a full training run will stay stable. Successful historical 07B also
changes target/head, differential learning rates, sampler, augmentation,
accumulation, stopping, selection and fold seed policy together.

The audit creates aggregate JSON, provenance and source-artifact lineage in
`runs/dinov3-collapse-audit-v2/`, and an online W&B `diagnostic-audit` artifact.
The artifact is downloaded and all payload checksums verified before the audit
is marked complete. Raw images, per-image representations, patient-level rows
and canary weights are excluded from its publication. Git receives the protocol,
aggregate findings and verification evidence. Any later rescue experiment
requires a separately frozen comparison with matched controls and budget.

## Execution amendment

The first technical audit (`hk15kjq5`, `dinov3-collapse-audit-v1`) completed
and retains all original evidence. Inspection found that indexing batches by
attempt count allowed different AMP skip counts to change the sequence seen
by successful optimizer updates. Those initial canaries are exploratory and
are superseded as controlled evidence. Revision 2 pins the first artifact and
all its checksums, reuses its unchanged saved-checkpoint/feature/gradient
evidence, checks identical training-image membership, and reruns only the five
canaries with matched successful-update batch order. A regression test covers
different synthetic overflow schedules. The old scientific study is unchanged.
