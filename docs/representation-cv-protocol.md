# Stage 08E · matched representation five-fold continuation

**Decision frozen before folds 1–4:** continue both 08C `letterbox_320` and
`dualview_320`, using training seed **20260903**. Reuse their completed fold-0
runs (`d692a52a`, `bb346444`); train exactly **eight** new jobs, sequentially.
This is the authorized continuation after [08D](results/2026-12-11-stage08d-gating.md).

| Control | Frozen choice |
| :-- | :-- |
| Cohort | 1,727 development images; historical holdout excluded |
| Membership | Existing five grouped folds; manifest SHA-256 `375169d0dfd5dee6589bfcdf18cd5d40aca0ea96cff35ca395bc03b7c1d65e43` |
| Primary comparison | Dual-view-320 minus matched letterbox-320 |
| Intended factor | Second anatomical view and its feature-fusion architecture |
| Image / augmentation | Same 320 × 640 letterbox; frozen crop and synchronized dual augmentation from 08C |
| Backbone / head | DINOv3 ConvNeXt-Tiny; standardized LN/dropout/zero-initialized regression head |
| Optimization | Train-only mean/std; standardized Huber δ=5; AdamW backbone LR 3e-5, head LR 2e-4, WD 1e-4 |
| Budget / stopping | Batch 16, AMP, at most 20 epochs, patience 5, MAE minimum change 1e-4; cosine floor 1e-6 |
| Resources | CPU threads 4, workers 2; one GPU job, allocator fraction 0.20, wait for 12 GiB free |
| Queue | Fold 0 reuse, then folds 1, 2, 3, 4; letterbox before dual in each fold |

The full `train_model` syntax tree and its global helper bindings match the
08C trainer. Only the stage/scope and per-fold provenance differ. The clean-Git
[reuse audit](../configs/representation-cv-reuse.json) checks all ten resolved
scientific recipes, both restored fold-0 bundles, prior batch-16 GPU preflight,
runtime packages and both existing global OOF inputs. It performs no fitting.
The original 08C files, results and preflight remain unchanged.

## Predeclared fixed OOF methods

Each new representation produces one manifest-ordered OOF vector. Existing
DINOv3 stretch and ImageNet OOF predictions are reused from the completed
matched low-LR study. Seven methods are reported:

1. DINOv3 stretch-256.
2. DINOv3 letterbox-320.
3. DINOv3 dual-view-320.
4. Global ConvNeXt: 50% DINOv3 stretch + 50% ImageNet stretch.
5. 50% DINOv3 stretch + 50% dual-view.
6. 50% global ConvNeXt + 50% dual-view.
7. Historical fixed sigmoid: `proxy=(global+dual)/2`,
   `w=sigmoid(clip((proxy-45)/2, -30, 30))`, prediction `(1-w)*global+w*dual`.

The sigmoid is explicitly a historical reference from Notebook 08E, with
threshold 45, temperature 2 and maximum dual weight 1. It is not a current
08D selected/refitted rule. No method uses true age or site at inference.
There is no learned fusion or full-OOF parameter search in this stage.

The [machine-readable specification](../configs/representation-cv.yaml) pins
all seven methods, the primary comparison and eight secondary comparisons.
Report pooled MAE, RMSE, R², bias, within-1/2/5-year accuracy, age-bin macro
MAE, explicitly named 45+ and historical 30+ tail macro MAE, plus fold/site/
age-bin tables and residual/absolute-error correlations. Use 1,000 paired
near-duplicate-group bootstrap draws with seed 20260903 for overall MAE
differences; secondary comparisons are unadjusted.

## Execution and evidence

The launcher detaches a Linux session, saves process identity and durable
logs, and refuses an existing queue. Each new job starts from clean Git and
uses the frozen recipe. Training uploads improved checkpoints; completion
publishes the complete scientific bundle. The controller restores and hashes
each bundle, reconstructs both five-fold OOFs, uploads/restores their bundles,
then publishes the seven-method summary. An independent CPU verifier checks
fold membership, train-only target statistics, optimizer groups, stopping,
recorded Git source bytes, formulas, all metric tables, nine intervals, cloud
states and restored payloads before marking the queue complete.

```bash
.venv/bin/python scripts/launch_representation_cv.py
.venv/bin/python scripts/status_representation_cv.py
```

Launch once from the repository root. Inspect an existing queue instead of
launching another. On failure, preserve partial outputs and investigate;
there is no automatic retraining, overwrite, specialist or extra-seed phase.
See [operations](operations.md) for log paths.

## Interpretation and boundary

These are validation-selected development OOF estimates after fold-0 screening,
not a fresh confirmatory test. Shared training folds and earlier selection
remain relevant. Conditional bootstrap intervals omit training, configuration
selection and seed uncertainty. The historical 288-image holdout was already
opened by Notebook 06 and is not loaded here. Multi-seed robustness remains a
later, separately specified fine-tuning phase. Stage 08F learned fusion needs
its own frozen protocol and does not start automatically.
