# Matched guarded tail continuation — fold 0

Stage 08G.1 server screen: **two new jobs, five epochs each, seed 20260903**.
Specification: [`tail-screen.yaml`](../configs/tail-screen.yaml).
Historical evidence: [08G/08G.1 audit](results/2026-12-12-tail-legacy-audit.md).
No full CV or additional training seeds start automatically.

| Component | Frozen choice |
| :-- | :-- |
| Population | Existing 1,727 development images; train folds 1–4 (1,382), score fold 0 (345) |
| Initialization | Identical verified 08E dual-view fold-0 base, W&B `bb346444`, selected epoch 16 |
| Control | LDS-only replacement sampling |
| Treatment | Same LDS × `1 + 0.6 sigmoid((age−45)/7.5)` |
| Weight handling | Training ages only; existing LDS smoothing/inverse-square-root weights, normalize then clip to [0.2,5.5] in both arms |
| Optimizer | Reset AdamW; backbone 8e−6, head 8e−5; weight decay 1e−4 |
| Budget / schedule | Exactly five epochs each; cosine LR to 5e−7, no early truncation |
| Numerical recipe | Physical batch 16, two workers, AMP scaler reset to 65,536, clip norm 5, deterministic execution |
| Remaining model recipe | Existing 320×640 global/local geometry, shared DINOv3 ConvNeXt-Tiny, diagnostic head, training-only target standardization, standardized Huber δ=5 |
| Resources | One training process, four CPU threads, GPU cap 20%; require 12 GiB free |

Both arms share initialization, optimizer/scaler reset, schedule, augmentation,
seed, sampling count and selection rule. Only the extra tail sampling factor
differs. The weighted samples and resulting augmentation assignments can
differ as a consequence. Record sampler mass and effective sample size.

The reference base was trained with uniform sampling and MAE selection.
Reusing it avoids ten unnecessary base fits, but differs from historical
08G.1's LDS/composite-selected Stage A. Other explicit deviations are seed
20260903 instead of historical fold-derived seeds, physical batch 16 instead
of batch 4 with accumulation 4, fresh AMP scaler, and **45+** rather than
historical **30+** tail selection. This is a controlled server continuation,
not an exact historical-score reproduction. Completed 08E/08F scores and
their source/config/proof files remain frozen.

## Selection and fallback

For each epoch, require finite metrics and, relative to the unchanged base:

- MAE ≤ base +0.25; RMSE ≤ base +0.40; age-bin macro MAE ≤ base +0.35.
- R² ≥ base −0.08; prediction SD ≥ max(3 years, 0.60 × base SD).

Choose the safe epoch minimizing `0.25 MAE + 0.15 macro MAE + 0.60 tail45
macro MAE`, with improvement >1e−4, retaining the first qualifying tie.
**Then** accept it only if its 45+ macro MAE improves the base by ≥0.10 years.
Otherwise the final model is the original base. This preserves the
historical best-safe-then-gain ordering; it does not choose the best of only
gain-qualified epochs. Preserve all five epoch predictions/metrics, safe
counts, gain-qualified counts, candidate model and final accepted/fallback
model even when the final outcome is rejection.

Primary comparison: **guarded mild-tail − guarded LDS-only 45+ macro MAE**.
Also report overall MAE and both arms versus the unchanged base (six paired
comparisons total). Use 1,000 paired whole-group bootstrap draws, seed
20260903. Tail macro averages the observed 45–60 and 60+ bins; discard draws
missing any observed tail bin and require at least 950 valid draws. Other
comparisons are secondary and unadjusted. These conditional intervals omit
training, checkpoint-selection and seed uncertainty. Both candidate selection
and screening use fold-0 labels; this is not a confirmatory test or nested CV.
Report both tail definitions, source and age-bin breakdowns.

## Private fold-correct Grad-CAM

After selection, use the actual final accepted/fallback checkpoint from
fold 0 on its own held-fold images. Choose two cases per observed age bin by
sorting SHA-256 of `tail-cam-v1|sample_id`, without using errors. Hook the
last spatial stage during the ordinary two-branch model forward; differentiate
the scalar age prediction, average spatial gradients, apply weighted
activation/ReLU and normalize each branch. CAM uses FP32; reported validation
predictions use the frozen AMP inference recipe. Degenerate zero maps are
explicitly counted.

Panels and case metadata stay in ignored `runs/.../private-cam/`. Upload only
aggregate branch statistics; model/numeric artifact manifests whitelist
payloads and exclude radiographs. Border/central fractions are descriptive
and are not tooth segmentation, proof of anatomical focus or causal evidence.

## Preflight, recovery and operation

Before scientific training, freeze/commit source and run technical preflight:
replay original base predictions, verify actual two-branch CAM forward parity,
perform two real updates at physical batches 2, 8 and 16, confirm both parameter
groups change, and replay serialized updated weights. Discard technical
weights; they do not enter candidate selection. Pin the cloud-restored
preflight proof in the specification before launch.

```bash
.venv/bin/python scripts/preflight_tail_screen.py
# Pin verified preflight in configs/tail-screen.yaml, commit/push, then:
.venv/bin/python scripts/launch_tail_screen.py
.venv/bin/python scripts/status_tail_screen.py
```

The detached controller runs the arms sequentially, backs up safe candidates
and the first-epoch resumable checkpoint, restores each completed 16-payload
bundle, writes the ten-payload summary and invokes independent verification.
Check `artifacts/tail-screen-controller.log` and
`runs/stage08g1-tail-screen-v1/logs/`. Failed/partial runs are preserved; do
not relaunch over them. The independent CPU verifier reconstructs all ten
epoch metrics, guard decisions, sampler weights, checkpoint tensor choices,
six intervals, subgroup tables, private CAM membership and cloud checksums.
It does not independently regenerate the CAM pixels. Historical holdout
and automatic five-fold continuation are excluded.
