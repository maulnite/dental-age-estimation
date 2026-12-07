# Metric definitions

All age errors are measured in years; tolerance accuracies are fractions
between 0 and 1. Bias is `prediction - age`: positive values overestimate age.

| Field in initial server baseline | Definition |
| :-- | :-- |
| `mae` | Mean absolute error across images |
| `rmse` | Square root of mean squared error |
| `r2` | scikit-learn coefficient of determination; missing for a constant/single target |
| `bias` | Mean signed error |
| `within_1y`, `within_2y`, `within_5y` | Fraction with absolute error ≤ the stated tolerance |
| `macro_mae` | Mean of the MAE values in observed age bins; each observed bin has equal weight |
| `adult_tail_macro_mae` | Initial server baseline: macro average over `45–60` and `60+` bins (45+) |
| `prediction_std` | Population standard deviation of predictions, a collapse diagnostic |

Age bins are left-closed: `[0,10), [10,18), [18,30), [30,45), [45,60), [60,∞)`.
Empty age bins do not contribute to macro averages. Group tables use only
observed groups, avoiding the categorical-groupby empty-row failure recorded
in Notebook 08C recovery.

## Historical tail definition differs

The literal `TAIL_BINS` in Notebooks 05, 06, 07A, 07B, 08A–08G.1, and 08F
is `['30–45', '45–60', '60+']`. Their metric named `AdultTailMAE` therefore
represents a **macro average across 30+ age bins**, not exclusively 45+ cases.
This is distinct from the 45+ sampling emphasis described in the tail-expert
notebooks. It is also distinct from a patient-weighted MAE restricted to 30+.

The first server baseline uses the explicit 45+ definition above for its
additional tail diagnostic. That field must not be compared directly with
historical `AdultTailMAE`. MAE, RMSE, and the six-bin macro definition do not
have this tail-definition difference. Future historical ports must implement
and name their 30+ and 45+ metrics explicitly before comparing values.

The completed five-fold aggregate names both fields explicitly:
`tail_45plus_macro_mae` averages the 45–60 and 60+ bin MAEs;
`historical_tail_30plus_macro_mae` averages the 30–45, 45–60, and 60+ bin
MAEs. Neither changes the original per-run metric files. Its `fold_mae_mean`
is an unweighted mean across folds, and `fold_mae_sample_std` uses sample
standard deviation (ddof=1); the primary OOF MAE pools all development rows.

## Evaluation scope

The first server baseline validates on development CV fold 0 and selects its
checkpoint using that same validation MAE. The score is a **development
selection estimate**. It is neither a complete five-fold OOF score nor an
independent holdout result. The original Notebook 01 used a different CLEAN V2
split/seed, so equal architecture settings alone do not establish exact score
reproduction.

The [five-fold extension](results/2026-12-07-baseline-fivefold.md) now covers
all 1,727 development images exactly once. Checkpoint selection still uses
each fold's labels, so its scope is `validation-selected-development-oof`.
It excludes the historical holdout and does not change the evaluation scope
of the earlier single-fold result.

Historical OOF scores also reflect validation-based checkpoint selection and
repeated development screening. Keep development claims separate from final
confirmatory evaluation; see `data-contract.md`.
