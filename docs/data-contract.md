# Data and evaluation contract

## Cleaning

- Raw notebook cohort: **2,123 rows**.
- CLEAN V2: `age_years >= 3.0`, keep first row per exact SHA-256, original
  metadata order preserved: **2,024 images**.
- CLEAN V3: remove the nine manually excluded IDs recorded in Notebook 02:
  **2,015 images**. Reproduce this historical list; do not invent retrospective
  reasons or further exclusions from prediction errors.
- Preserve the 24 historical pHash candidate edges as connected groups. These
  are duplicate *candidates*, not proven repeated patients. Patient identity
  cannot be guaranteed without patient identifiers.
- Verify metadata SHA-256 against image bytes and decode all included files.
  Fail when schema, hashes, file resolution, or expected counts differ.

## Split identities

| Protocol | Cleaning | Split seed | Outer split | Inner split |
| :-- | :-- | --: | :-- | :-- |
| `legacy01_cleanv2_seed42` | V2 | 42 | 7-fold SGKF; test=0, val=1 | None |
| `legacy07b_cleanv3_seed20260903` | V3 | 20260903 | 7-fold SGKF; historical holdout=0 | Development 5-fold SGKF; seed+707 |

Stratify by `source + age_bin`, group by connected pHash candidate component.
Use left-closed bins `[0,10), [10,18), [18,30), [30,45), [45,60), [60,∞)`.
Maintain metadata order, union direction, and scikit-learn version when comparing
with the source. Expected 07B cohort: **1,727 development / 288 holdout**.
Equal counts alone do not prove identical membership. The notebook does not
record a complete original software lock. On 2026-12-07, original 07B and 08E
OOF CSVs were recovered from Kaggle: all 1,727 sample IDs, ages, sources,
near-duplicate group IDs, and five-fold assignments match the server manifest,
with zero mismatches. The development cohort and CV membership are therefore
confirmed against historical artifacts. See [recovery verification](legacy-recovery.md).
The initial audit artifact retains its original pre-confirmation status; the
recovery report supplies additive evidence without changing frozen files.

Notebook 01 and 07B use different seeds and cleaning populations. Their holdout
memberships must not be treated as interchangeable. The server development
baseline started with 07B development fold 0 and now covers all five development
folds. It is explicitly a new baseline on that protocol, not an exact Notebook
01 or 07B model-recipe reproduction. See the
[completed five-fold report](results/2026-12-07-baseline-fivefold.md).

## Shared server comparisons

Orie authorized harmonizing new methods under
[`server-harmonized-v2`](comparison-protocol.md). The primary backbone family
keeps the verified development manifest/folds, seed 20260903, baseline input
and training recipe, and metric definitions fixed. Historical notebook recipes
remain references and are not silently mixed into that controlled ranking.
Changes that define a separate experiment, such as cross-site populations,
must be specified in a separate family with matched controls. All initial
exploratory/diagnostic/CV runs use only training seed 20260903; later multi-seed
fine-tuning robustness keeps these split assignments fixed. Existing dataset
manifests and completed run provenance are preserved.

## Holdout history

Notebook 06 **already opened** its 288-image holdout (MAE 3.232). Reproducing its
metrics does not make that cohort newly unseen. Subsequent model selection
must use development data; a new confirmatory claim needs a frozen protocol and
an independently justified test cohort. Baseline commands have no holdout
evaluation path.

OOF predictions selected by the same fold's validation labels (early stopping,
specialist acceptance) are development estimates. Cross-fitting the fusion
reduces direct meta-fit leakage but does not turn these into an untouched test
estimate, especially when configurations were screened repeatedly.

Metric names and historical tail-bin differences are defined in
[`metrics.md`](metrics.md). Do not compare differently defined tail averages.

## Storage and provenance

Git stores source/configuration and aggregate research reports. Data,
patient-level manifests/predictions, and weights are ignored. Every data
preparation records source identity/revision, metadata and image hashes,
configuration, dependency versions, split digest, counts, and leakage checks.
W&B tracks aggregate metrics, config, data-provenance artifacts, and models;
radiographs are never uploaded by this pipeline.
