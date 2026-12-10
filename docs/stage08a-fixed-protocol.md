# Stage 08A — fixed 50/50 ConvNeXt ensemble

Orie authorized this step on **2026-12-10** after the completed
[matched low-LR five-fold comparison](results/2026-12-10-convnext-lr-fivefold.md).
The family is `stage08a-fixed-convnext-v1`. This stage performs **zero new model
training jobs**, uses the existing development OOF arrays, and runs on CPU.
The [frozen specification](../configs/stage08a-fixed.yaml) is committed before
calculating the new ensemble's actual development score.

**Completed 2026-12-10 at 11:08:42 UTC:** fixed blend MAE **2.7593** versus
DINOv3 **2.8154**, with conditional paired CI for the difference
**[−0.1117, +0.0035]**. The interval crosses zero. The new W&B bundle's 14
payloads and both inputs' 16 payloads verified. See the
[complete result and interpretation](results/2026-12-10-stage08a-fixed.md).

## Hypothesis and inputs

Do the two low-LR ConvNeXt models make sufficiently complementary errors for
a fixed arithmetic average to improve development MAE over DINOv3, the primary
reference selected in the preceding family?

| Input | Fixed artifact | Existing OOF MAE |
| :-- | :-- | --: |
| DINOv3 ConvNeXt | `convnext-lr-fivefold-v1-convnext_tiny_dinov3-oof:v0`, run `2vgl5vg8` | 2.8154 |
| ImageNet ConvNeXt | `convnext-lr-fivefold-v1-convnext_tiny_imagenet-oof:v0`, run `ilwsxgzq` | 3.0250 |

Both inputs cover the exact same **1,727 development images**, historically
verified five folds, candidate near-duplicate groups and base training seed
**20260903**. Both were trained with backbone LR 3e-5, head LR 2e-4 and the
same standardized head/target bundle. Their original model/OOF files remain
unchanged. Full source, data, environment, policy and artifact checks continue
to validate through the frozen parent family.

Before analysis, rehash each input OOF bundle and its eight downloaded payloads,
verify pinned artifact/run/file identities, recipe/fold metadata and clean
provenance, and independently recompute its metrics. Reject missing/duplicate
IDs, changed labels/source/groups/folds, incomplete coverage or nonfinite
predictions. Align by sample ID in frozen manifest order before combining.
Only the development manifest is loaded; this analysis never loads radiographs
or scores the historical holdout.

## One fixed formula

```text
prediction = 0.5 × DINOv3 prediction + 0.5 × ImageNet prediction
```

Use float64 arithmetic, without clipping, rounding, calibration, weight search
or a per-image/age/site/fold switch. The formula receives predictions only;
ground-truth ages are used for evaluation and explicitly labelled diagnostics.
Retain the result even if it is worse than either base. DINOv3 remains the
predeclared primary reference; ImageNet is a secondary comparison.

The deployable results table contains exactly both bases and the fixed blend.
No oracle prediction enters that table, the exported prediction columns or
any weight/recipe choice.

## Evaluation and complementarity

Report pooled and per-fold MAE, RMSE, R², bias, macro age-bin MAE, within-1/2/5
years, 45+ macro MAE and the distinct historical 30+ macro MAE. Report source
and age-bin subgroups using the existing metric definitions.

- Base residual Pearson/Spearman and absolute-error Pearson correlations.
- Strict per-image base-model win fractions and exact floating-point ties.
- Prediction disagreement mean and 90th percentile, opposite residual-sign
  fraction, and the fraction where the blend beats both endpoint predictions.
- Disagreement quartiles formed from absolute prediction disagreement only.
  Equal values remain in the same bin; duplicate quantile edges are dropped,
  and constant disagreement forms one bin. Report actual counts and both
  fixed-reference MAE differences in each bin. These are descriptive subgroups.
- A label-informed best-of-two **hard-selection oracle**, with ties assigned
  to DINOv3. It is nondeployable and bounds selecting one endpoint per image;
  **it is not a lower bound for every weighted blend**. Averaging opposing
  errors can beat both endpoints. Oracle headroom does not establish that
  a learnable gate can identify the better model.

Two predeclared paired comparisons are **fixed blend − DINOv3** (primary) and
**fixed blend − ImageNet** (secondary). Negative means lower blend MAE.
Use the parent's near-duplicate-group paired bootstrap: **1,000 draws**, analysis
RNG **20260903**, common draws and 95% percentile intervals. This estimates
overall pooled MAE differences, not tail macro-MAE intervals. Tail metrics
remain point estimates; do not confuse a pooled tail MAE with a macro average.

Intervals condition on the already fitted predictions, omit training/recipe
selection uncertainty, and do not provide a multiple-comparison guarantee for
exploratory subgroups. There are no new training-seed replicas.

## Historical scope and deviations

The historical reference is
[`08a-oof-error-complementarity-crossfitted-ensemble.ipynb`](../notebooks/archive/08a-oof-error-complementarity-crossfitted-ensemble.ipynb),
especially cells 16/18/20/22 for complementarity, oracle and fixed blending,
and 40/42/44/46 for subgroup/fold/disagreement audits. The notebook and original
reference files are preserved byte for byte.

This reproduces the **fixed-blend/complementarity branch** under the server's
harmonized recipe, not the full historical notebook or its scores. The old
notebook also searches two-model MAE/composite weights and a three-model simplex,
then selects among ensembles. Those learned-weight comparisons and EfficientNet
are outside this specifically authorized fixed-pair step. The server uses
group resampling (1,000 draws) rather than the notebook's 10,000 image-level
draws. Current 45+ and historical 30+ tail definitions are both named explicitly.

No coefficient is learned here, so there is no meta-model to cross-fit. This
does not make the inputs an independent test: validation labels selected base
checkpoints, and earlier development results informed recipe/model choices.
Future learned weights/gates require a separately frozen cross-fitting protocol.

## Execution, artifacts and completion

```bash
# Read-only validation; does not calculate the new blend's score.
.venv/bin/python scripts/run_fixed_ensemble.py --validate-inputs
# Historical execution command; the completed output directory refuses overwrite.
.venv/bin/python scripts/run_fixed_ensemble.py
```

All **98 tests passed** before analysis. They include ID-based alignment,
changed-group rejection, label-free predictions under changed truth, no
implicit clipping, invalid vector rejection, tie-safe disagreement bins,
source/weight guard failures, and the case where averaging beats the
hard-selection oracle. Both parent OOF inputs were read-only validated with
their original MAEs and all **16 restored input payloads** matching.

W&B starts before actual input loading/scoring, links both immutable OOF
artifacts, and records configuration, Git/environment/input/source identities,
all deployable metrics and separate oracle diagnostics. A private versioned
`cross-validation` artifact contains numeric OOF predictions and aggregate
tables, with SHA-256 checksums; it contains no radiographs. The runner downloads
and verifies every payload before marking the study complete.

Outputs are in `runs/stage08a-fixed-convnext-v1/` (ignored): config/provenance,
input lineage, predictions, metrics, fold/subgroup tables, paired bootstrap,
correlations, disagreement quartiles, oracle diagnostics and report. Status is
durable in `status.json`; existing directories are never overwritten. A failed
upload/restore preserves local files for inspection rather than silently
rerunning or tuning. Git receives only source/config and aggregate results.
No training, learned fusion, extra seed or later stage starts automatically.
