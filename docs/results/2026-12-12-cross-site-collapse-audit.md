# Cross-site collapse audit — completed

**The IIUM model remains nearly constant in FP32. Image-to-image variation
has already shrunk in the late backbone, before the regression head.**
This localizes an observed failure in the saved representation. It does not
establish which training choice caused it.

The audit uses the existing [source-only cross-site screen](2026-12-12-cross-site-screen.md)
checkpoints, seed **20260903**, and **zero optimizer updates**. All **282
pre-execution tests** passed. Computation/diagnostics took **122.9 seconds**;
cloud upload, restore and independent verification followed separately.
No rescue training, additional seed or historical-holdout evaluation occurred.

**[Protocol](../cross-site-collapse-audit-protocol.md) ·
[Pinned config](../../configs/cross-site-collapse-audit.yaml) ·
[Independent aggregate proof](cross-site-collapse-audit-verification.json) ·
[W&B bo6zqusa](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/bo6zqusa)**

![Branch-separated feature variation and inference precision](../assets/cross-site-collapse-audit.svg)

## FP32 preserves the failure

All three saved states receive the **same 270 IIUM fold-0 images**, using the
original deterministic transforms and physical batch 16. These are source
validation for the IIUM models and the already-evaluated target for FKG.
Their different training populations preclude a new controlled model ranking.

| Checkpoint | AMP MAE | FP32 MAE | AMP prediction SD | FP32 prediction SD |
| :-- | --: | --: | --: | --: |
| IIUM best, epoch 1 | 10.257008 | 10.256901 | 0.00217560 | 0.00200140 |
| IIUM last, epoch 6 | 10.448387 | 10.448336 | 0 | 0.00009551 |
| FKG best, epoch 15 | 4.887529 | 4.887764 | 12.09413635 | 12.09464079 |

All values are years. All **three AMP replays match** their original
vectors within 1e-6 (largest difference **7.11e-15** years). IIUM-best FP32 predictions
range only **22.513498–22.523907**; IIUM-last only **26.758696–26.759340**.
Maximum AMP–FP32 differences are 0.001905 years for IIUM best, 0.000420 for
IIUM last and 0.018059 for the healthy FKG reference.

Inference quantization does not sufficiently explain the near-collapse.
FP32 inference cannot undo changes already incurred during AMP training;
this audit does not exclude a contribution from training precision.

## Variation shrinks before the external head

The panel contains **12 IIUM training images**, two per age bin, chosen by a
fixed hash rule before inference. No errors informed selection. All four
states, including original pretrained initialization with a zero regression
head, receive identical images. Global/local calls are kept separate.

Mean coordinate population SD of the FP32 feature matrix:

| State | Global pooled features | Local pooled features | Fused external LayerNorm |
| :-- | --: | --: | --: |
| External pretrained initialization | 0.27200494 | 0.29974691 | 0.13267257 |
| IIUM best | 0.00204950 | 0.00167781 | 0.00101454 |
| IIUM last | 0.00012921 | 0.00011890 | 0.00007005 |
| FKG best | 1.19613739 | 1.18830335 | 0.52418730 |

Relative to initialization, IIUM-best global/local pooled variation is
**0.754% / 0.560%**; IIUM-last **0.0475% / 0.0397%**. The healthy FKG state
retains substantial variation on these same IIUM images. In the global
branch, stem/stages 0–1 remain of similar scale, while contraction is clear
at stages 2–3 and the pooled output. Spatial channel means summarize earlier
layers; they do not establish equality of full spatial activation maps.

All 768 pooled coordinates still vary above 1e-6 in these FP32 panels.
The representation is strongly homogenized, not identically zero. The
initial zero head correctly returns a constant age despite varying features;
its expected behavior is distinct from the trained IIUM backbone's shrinkage.

## Initialization, statistics and optimizer checks

- Both directions reconstruct the exact original pretrained backbone
  fingerprint; no mixed-site warm start was used. IIUM source-training mean
  and sample SD are **29.410242 / 14.029732** years; saved age buffers equal
  their FP32 representations. FKG buffers also match its source-training ages.
- AdamW groups, learning rates, weight decay, scheduler epoch and scaler
  states are recorded and checked against the original recipe/history.
  Serialized AdamW step counters match cumulative successful updates:

| Saved state | Epoch | Successful updates | AMP skips |
| :-- | --: | --: | --: |
| IIUM best | 1 | 66 | 2 |
| IIUM last | 6 | 406 | 2 |
| FKG best | 15 | 296 | 4 |

These are overlapping checkpoint histories; do not sum the rows. Full
training totals remain **396/four** for FKG and **406/two** for IIUM,
combined **802 updates/six skips**. The initial screen prose's IIUM-only
404/four attribution has a [documented erratum](2026-12-12-cross-site-screen.md).

All **184 named parameter tensors** in each saved state are finite and
changed from initialization. In a two-image FP32 eval-mode autograd check,
all **180 backbone gradient tensors** of each trained state are finite and
nonzero. The zero head at initialization gives expected zero backbone
gradients. These bounded gradients do not prove that every historical
training update was numerically healthy.

Complete model-state digests are **bitwise unchanged** by replay, hooks and
autograd. No optimizer is constructed or stepped in the audit.

## Reproducibility and independent verification

Computation started from clean Git **`dcafce6`**. Numeric-only artifact
`cross-site-collapse-audit-v1:v0` contains ten checksummed payloads: config,
provenance, selected-row metadata, replay predictions, feature matrices,
feature statistics, parameter drift, optimizer checks, gradients and summary.
Outputs remain under `runs/cross-site-collapse-audit-v1/`; the downloaded copy
is `artifacts/restored/bo6zqusa/`. Radiographs and patient-level files are
excluded from public Git; no radiographs were uploaded to W&B.

The independent CPU verifier checks **all ten local/downloaded payload
hashes**, exact cohort/hash-selected panel membership, **192 feature
matrices**, branch-fusion consistency, **1,620 replay predictions**, all
precision metrics/differences, saved optimizer counters, source age buffers,
source commit/pins and finished cloud state. The public proof contains
aggregate statistics only. All checks pass.

The frozen v1 verifier encountered a status-schema incompatibility with a
legacy training helper. An additive v2 verifier reads scope flags from the
immutable summary; it preserves the original verifier, configuration, run
status and all cloud payloads. Its source hash and clean verification commit
are recorded separately in the proof. No GPU replay was needed for the fix.

## Next experiment

A bounded, separately frozen **source-only IIUM training repair** is the
next useful step, with the failed run retained as its control. It should
change one optimization factor at a time, monitor source-validation MAE and
prediction spread, and select without FKG target labels. The present audit
does not choose a successful repair or justify domain-adaptation claims.
Additional seeds remain deferred. No new training has been launched here.
