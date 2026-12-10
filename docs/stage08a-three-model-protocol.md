# Stage 08A — secondary three-model simplex ensemble

Authorized by Orie on **2026-12-10** after reviewing the remaining historical
08A branch. Family: `stage08a-three-model-v1`. Freeze this protocol,
[configuration](../configs/stage08a-three-model.yaml) and scientific sources
before fitting any new coefficient on the actual OOF predictions.

**Completed 2026-12-10 at 13:30:06 UTC**, frozen source `8e5d6ad`: three-model
MAE **2.7188**, matched pair **2.7475**, fixed **2.7593**. The primary matched-pair
interval crosses zero. All 14 new and 52 parent payloads verified; 129 tests
passed. See the [complete report](results/2026-12-10-stage08a-three-model.md).

## Inputs and intended factor

Use the existing low-LR ConvNeXt DINOv3 (`2vgl5vg8`) and ImageNet (`ilwsxgzq`)
OOF arrays, and add the completed EfficientNet-B0 baseline (`7i7qdddo`, artifact
`baseline-efficientnet-fivefold-v1:v0`). Keep all **1,727 development rows**,
five historically verified grouped folds and training seed **20260903**.
Read no radiographs and score no historical holdout.

The [previous two-model scalar branch](results/2026-12-10-stage08a-crossfit.md)
and [fixed 50/50 control](results/2026-12-10-stage08a-fixed.md) remain immutable.
Rehash five restored parent bundles: two base OOFs (16 payloads), fixed blend
(14), previous cross-fitted weights (12), EfficientNet OOF (10): **52 payloads**.
Validate IDs/ages/sites/bins/groups/folds, clean provenance, source/environment,
metrics, original EfficientNet fold configs and per-fold prediction membership.
Both prior CF-MAE and CF-Composite predictions are reused without refitting.

EfficientNet uses its original native head/raw-age target and common LR 2e-4.
The ConvNeXt pair uses standardized head/target and backbone LR 3e-5, head LR
2e-4. This is an **ensemble pipeline comparison** using available predictions;
it does not isolate architecture/pretraining from the training recipe. No
backbone retraining, preprocessing change, new split or additional seed occurs.

## Frozen searches and matched control

```text
prediction = wD × DINOv3 + wI × ImageNet + wE × EfficientNet
(wD, wI, wE) = (i/20, j/20, k/20), nonnegative integers i+j+k=20
```

There are **231** triples, including all vertices and the zero-EfficientNet
boundary. Enumerate increasing `i`, then increasing `j`, with `k=20-i-j`.
Select the first exact float64 minimum in this order. This explicit tie rule
replaces the old notebook's unspecified pandas sort tie handling; otherwise
the simplex and MAE objective follow historical cell 32.

For held folds 0–4, compute each candidate's **pooled meta-training MAE** on
the other four folds only, choose its weight triple, and apply it unchanged
to every held row. Held ages or subgroup performance never choose weights.
Also record meta-training macro/composite values descriptively; neither is
an additional optimization objective in this branch.

Run a matched two-model control, `cf_two_mae_step05`, by restricting the **same
grid** to `wE=0`, leaving 21 candidates. This controls the change in grid
resolution versus the old two-model CF-MAE search (101 weights, step 0.01).
The treatment is permitting EfficientNet to receive weight; the primary
reference has identical resolution, ordering, fitting rows and MAE objective.
Both searches are deterministic, ten fold/rule fits total.

No intercept, calibration, clipping, rounding, patient-specific routing,
adaptive grid, full-OOF refit, additional objective or post-score winner
selection. Nonzero EfficientNet weights alone do not prove useful improvement;
the held-fold comparisons must establish what happens. Ties are reported.

Save all **1,155 candidate rows**, ten selected rule/fold rows, five split
audits with row/group counts and membership digests, and all eight prediction
vectors: three bases, fixed blend, prior CF-MAE/Composite, matched 0.05 pair
and the new three-model ensemble. Keep every unfavorable result.

## Predeclared comparisons and interpretation

Primary: **three-model − matched two-model step-0.05 OOF MAE**.
Secondary: three-model versus fixed 50/50, prior two-model CF-MAE step 0.01,
and DINOv3 alone. Report all four without multiplicity correction or choosing
a different primary reference after seeing the scores.

Report pooled/per-fold MAE, RMSE, R², bias, macro age-bin MAE, within-1/2/5-year
accuracy, source/age breakdowns, explicit 45+ and historical 30+ macro MAE,
and the equal MAE/macro composite. Export base residual/absolute-error Pearson
correlations as descriptive complementarity diagnostics. No oracle or held
subgroup result selects routing, a weight or a new experiment.

Use **1,000 paired near-duplicate-group bootstrap draws**, RNG **20260903**,
pooled MAE differences, fitted predictions and weights fixed. No refitting
inside bootstrap; intervals omit base-model/weight estimation, earlier recipe
and checkpoint selection, multiple-comparison and training-seed uncertainty.
No tail/composite CI or seed-robustness claim follows from these intervals.

This remains **development cross-fitting, not fully nested evaluation**.
The other folds' base OOF features may have come from models trained on the
current held fold. Their checkpoints were also validation-selected and the
recipes informed by earlier exploration. The old holdout was opened in
Notebook 06 and remains excluded. Five folds are not independent seeds.

This completes the planned deployable simplex branch of historical 08A under
the server protocol; it is not exact historical-score replay. The old global
OOF optimistic search and post-hoc winner selection are omitted deliberately.
08B stacking/gating and later image training are separate subsequent families.

## Execution and verification

```bash
.venv/bin/python scripts/run_three_model_ensemble.py --validate-inputs
.venv/bin/python -m pytest -q
# Commit/push the frozen implementation before fitting.
.venv/bin/python scripts/run_three_model_ensemble.py
.venv/bin/python scripts/verify_three_model_ensemble.py
```

CPU only, four threads, process-local GPU visibility disabled. W&B starts
before validating/fitting and links all five parent artifacts. Record config,
clean Git revision, environment, seeds, source/data hashes, memberships,
coefficients, metrics and artifact checksums. Never overwrite prior results.
Mark complete only after downloading and checking the new cloud bundle.

The independent verifier uses an alternative integer enumeration and scalar
candidate loop to reconstruct all choices and predictions, every metric table,
correlations and a separate grouped-difference bootstrap. It checks source
hashes at the recorded clean commit and finished cloud runs. Synthetic tests
cover simplex completeness, held-label isolation, a useful third model,
boundary restrictions, exact ties, coefficient serialization and invalid
membership/nonfinite inputs. No dependencies are replaced; no patient-level
export, image or checkpoint enters Git.
