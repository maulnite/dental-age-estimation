# Stage 08F · cross-fitted global/dual fusion

**Frozen before real-data fitting.** Continue the methods in historical
Notebook `o8f-crossfitted-dual-fusion-optimization.ipynb`, using the verified
[08E predictions](results/2026-12-11-representation-fivefold.md).
This is a CPU-only study with **20 meta-rule fits**, no image retraining,
and training/meta seed **20260903**.

## Question and fixed inputs

Does learned routing improve the existing fixed global/dual 50/50 blend?
The **single primary comparison** is cross-fitted logistic disagreement
gate minus fixed 50/50, selected from the historical method plan before
fitting on the new OOF inputs. Keep every predeclared method and comparison.

| Control | Frozen choice |
| :-- | :-- |
| Population | 1,727 development images / 1,708 near-duplicate groups |
| Membership | Existing five grouped folds; no re-splitting |
| Manifest SHA-256 | `375169d0dfd5dee6589bfcdf18cd5d40aca0ea96cff35ca395bc03b7c1d65e43` |
| Global expert | Existing 50/50 DINOv3 stretch + ImageNet ConvNeXt OOF |
| Dual expert | Five-fold DINOv3 dual-view-320 OOF `prxl8ll8` |
| Fixed control | Global/dual 50/50, OOF MAE 2.6805 |
| Extra historical control | Already frozen 45/2 sigmoid from 08E |
| Input summary | Verified 08E run `1eu04w0t`, artifact version `v0` |
| CPU / GPU | Four CPU threads; CUDA hidden; no GPU training |

The input loader restores/hash-checks four numeric bundles: both global base
OOFs, dual OOF and the 08E summary (**34 payloads**). It reconstructs global,
dual, fixed and historical-gate predictions and metrics independently, checks
all metadata against the frozen development manifest and preserves prior
source/runtime evidence. Checksum-pinned paths and identities are in the
[machine-readable specification](../configs/stage08f-fusion.yaml).

## Four predeclared methods

Every held fold `k` is scored using a rule fitted on the other four folds.
All near-duplicate groups remain in one fold. Search objective is meta-training
MAE; no true age or site enters the inference feature API.

| Method | Frozen training rule |
| :-- | :-- |
| Constant dual weight | 1,001 values from 0 to 1, inclusive, step 0.001 |
| Piecewise predicted-age gate | Proxy `(global+dual)/2`; boundaries 18, 30, 45, 60; five bins; same 1,001-point search per bin with at least 20 rows; otherwise global-weight fallback; shrink toward learned meta-training global weight by `n/(n+100)` |
| Capped sigmoid | Thresholds 30–60 step 2; temperatures 2, 4, 6, 10, 15, 20; lower caps 0, .15, .25, .35, .45; upper caps .5, .6, .7, .8, .9, 1; 2,880 candidates, fixed product order |
| Logistic disagreement gate | Train-only StandardScaler; LogisticRegression C=.2, balanced class weights, max_iter=2000, seed 20260903; other parameters explicitly pinned |

For all grid searches, the first exact minimum in declared candidate order
wins. Sigmoid logits are clipped to [-30, 30]; the capped weight is
`min_w+(max_w-min_w)*sigmoid((proxy-threshold)/temperature)`. Predictions are
`(1-weight)*global+weight*dual`, with weights in [0, 1] and no age clipping.

The logistic target is `abs(dual-y) < abs(global-y)` on meta-training rows;
global wins exact ties. Its five features are global prediction, dual
prediction, their mean, **dual minus global**, and absolute disagreement.
The scaler and classifier see only the four meta-training folds. A single
class uses its constant training-class probability. Convergence failures
stop the run. All 20 fitted rules, including numeric scaler/coefficients,
are saved in portable JSON and replayed against held predictions.

## Metrics and diagnostics

Report all four controls and four fitted methods: pooled MAE, RMSE, R²,
bias, within-1/2/5-year accuracy, age-bin macro MAE, explicit 45+ and historical
30+ tail macro MAE, and MAE/macro composite. Preserve per-fold, institution,
age-bin and disagreement-quartile tables, plus predicted-age routing behavior.

Predeclare **11 comparisons**: all four learned methods versus fixed 50/50,
the three routing methods versus learned constant, and all four learned methods
versus global. Only logistic minus fixed is primary. Use **1,000 paired group
bootstrap resamples** with seed 20260903, without refitting; secondary intervals
are unadjusted. Do not choose a winner first and test only that winner.

Hard endpoint and continuous convex oracles use true labels **only as
nondeployable diagnostics**, in a separate JSON artifact. They never enter
the inference-method table, feature set, fit selection or promotion rule.
Expert win fractions, disagreement and error correlations are diagnostic.
Quartile boundaries preserve ties, including the constant-disagreement case.

## Provenance and interpretation

Commit the spec/source before fitting. Start private W&B tracking before
validation/fitting; save config, clean Git identity, source/spec/data hashes,
runtime versions, fold membership digests, complete search curves and selected
parameters. Numeric row predictions are retained in ignored project storage
and private W&B for recovery; radiographs are never uploaded. After publication,
download the bundle and independently refit all 20 rules, replay the downloaded
JSON, recompute all tables/oracles/11 intervals and check cloud run completion.
Mark the controller complete only after verification passes.

This harmonizes historical 08F by replacing its post-hoc best-only row bootstrap
with predeclared comparisons and the shared grouped bootstrap. Defensive
single-class/sparse-bin handling, portable JSON and explicit tail names are
documented server implementation choices. The original notebook is preserved.

These remain **validation-selected development OOF estimates**. Excluding
direct held labels from fusion fitting does not remove dependencies through
the base models' overlapping training folds, checkpoint selection or earlier
method screening. The estimates are not fully nested. Conditional intervals
omit image-training, meta-fitting, seed and configuration-selection uncertainty.
Notebook 06 already evaluated the historical holdout; it remains excluded.
There is no full-OOF refit, additional seed, image training or automatic 08G
tail-specialist promotion in this stage.

## Commands

```bash
.venv/bin/python scripts/run_dual_fusion.py --validate-inputs
.venv/bin/python scripts/launch_dual_fusion.py
.venv/bin/python scripts/status_dual_fusion.py
```

Launch once from committed project root. The detached session writes durable
logs and a PID/start-ticks receipt. Existing outputs or launch receipts are
never overwritten; inspect partial state before any recovery.
