# Saved cross-site checkpoint audit

Authorized 2026-12-12 after the [source-only screen](results/2026-12-12-cross-site-screen.md).
This technical diagnostic uses existing weights and seed **20260903**.
There are **zero optimizer updates**, no checkpoint selection, and no new
training run or historical-holdout evaluation. Parent files remain frozen.

## Questions and fixed inputs

1. Does the IIUM model remain nearly constant with FP32 inference?
2. Where does image-to-image feature variation shrink: the backbone or head?
3. Do serialized age buffers, initialization, optimizer groups and AdamW
   counters match source-training statistics and the original epoch logs?

The four states are the original external pretrained backbone with a zero
IIUM-standardized head, IIUM best (epoch 1), IIUM last (epoch 6), and FKG best
(epoch 15). Their original W&B bundles, checksums, parent verification,
environment and scientific sources are pinned in
[`cross-site-collapse-audit.yaml`](../configs/cross-site-collapse-audit.yaml).
The healthy FKG state is a technical reference, not a new candidate.

## Computation

- Replay the **same 270 IIUM fold-0 images** in AMP and FP32, batch 16, for
  all three saved states. For IIUM these are source-validation rows; for FKG
  they are its already-evaluated target rows. Require AMP agreement with the
  original per-image vectors within 1e-6 years. No new target cohort is opened.
- Trace **12 IIUM training images**, two per age bin, chosen by sorting
  SHA-256(`cross-site-audit-v1|sample_id`) within bin. No error-based choice.
  All four states and both precisions receive the same deterministic
  validation transforms, batch 2. Global and local backbone calls are kept
  separate. Store spatial channel means and native pooled vectors, fused
  inputs, external LayerNorm output, standardized head output and raw ages.
- Compute per-coordinate population SD, varying-coordinate counts (>1e-6)
  and RMS. Variation refers to different images within the same view.
  Spatial means cannot establish equivalence of full spatial activation maps.
- Read-only FP32 eval-mode autograd on the first two selected training
  images uses the original raw-age Huber(delta=5)/source-training-SD² loss.
  Zero backbone gradients at initialization are expected from the zero head.
  No optimizer is constructed or stepped. Verify the complete model-state
  digest before/after replay, hooks and autograd.
- Compare all named parameters against external initialization; inspect
  AdamW steps/groups, scaler state, cosine epoch and source-training age
  buffers in the saved checkpoints. Count original updates/skips per direction.

CPU threads 4, workers 2, one GPU process, CUDA memory fraction .2 and at
least 12 GiB free. A batch-2 FP32 smoke forward precedes batch-16 replay.
Numeric features, predictions, provenance and checksums are backed up to
private W&B; no images are uploaded. Public results contain aggregates only.

## Verification and limits

Download the numeric bundle, verify every checksum, independently reconstruct
feature statistics, branch fusion, cohort membership, prediction metrics,
precision differences and checkpoint update counters on CPU. Verify the
clean source commit and finished cloud run. Publish the aggregate proof.

FP32 inference can diagnose inference quantization; it cannot undo damage
incurred during AMP training. Localization does not prove which optimization
choice caused collapse. Parameter drift and gradients are diagnostics, not
causal intervention evidence. Any rescue needs a separately specified matched
experiment, preserving the original failed run and seed.

```bash
.venv/bin/python scripts/audit_cross_site_collapse.py
.venv/bin/python scripts/restore_run.py RUN_ID --config configs/cross-site-collapse-audit.yaml
.venv/bin/python scripts/verify_cross_site_audit_v2.py
```

**Verification-only amendment:** the frozen v1 verifier called a legacy
training-result helper that requires `holdout_evaluated` in `result.json`.
This audit records the flag in its immutable `summary.json`. The additive
v2 verifier checks both local/downloaded checksum manifests and those summary
scope flags directly, then performs the same CPU numeric reconstruction.
Original sources, configuration, result files and W&B bundle remain intact;
no inference or training is repeated for this schema correction. The proof
records both the original computation commit and the v2 verifier identity.
