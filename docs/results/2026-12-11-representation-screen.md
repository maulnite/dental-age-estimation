# Stage 08C — representation screening completed

**Dual-view-320 has the lowest fold-0 MAE, 2.5247 years**, versus direct
stretch **2.5871** and matched single-view letterbox-320 **2.6428**. Its
checkpoint was selected at epoch **16/20**. All three new jobs finished
20 epochs; the original stretch control was validated and reused.

The primary dual-view minus letterbox-320 difference is **−0.1181 years**,
conditional grouped-bootstrap 95% CI **[−0.2516, +0.0082]**. The interval
crosses zero. This is a promising single-fold development candidate, not
established five-fold or independently tested improvement.

**[W&B yo4nlvx4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/yo4nlvx4)
· [Frozen protocol](../representation-screen-protocol.md)
· [Verification](representation-screen-verification.json)**

![Completed representation screening](../assets/representation-screen.svg)

## Same population and training controls

All four variants score the same **345 development fold-0 images** from
the frozen 1,727-image manifest. There are **1,382 training images** and
**341 near-duplicate candidate groups** in this validation fold. Training
seed is **20260903**; common physical batch 16, backbone/head LR 3e-5/2e-4,
standardized head/target, Huber delta 5 raw years, maximum 20 epochs,
patience 5 and MAE checkpoint selection are unchanged.

The intended factors are aspect-preserving letterbox geometry, resolution
and the local-view/fusion bundle. Dual-view uses a shared backbone and
concatenated global/local/absolute-difference features, with a larger head;
the gain cannot be attributed solely to extra anatomical information.

## Complete results

| Variant | Best epoch | MAE | RMSE | Macro MAE | 45+ macro MAE |
| :-- | --: | --: | --: | --: | --: |
| Stretch 256, reused | 18 | 2.5871 | 3.7822 | 3.6212 | 7.1307 |
| Letterbox 256 | 20 | 2.6369 | 3.8295 | 3.7016 | 7.2994 |
| Letterbox 320 | 17 | 2.6428 | 3.7882 | 3.6443 | 7.1887 |
| Dual-view 320 | 16 | **2.5247** | **3.6160** | **3.3303** | **6.3074** |

Letterboxing alone slightly worsens MAE here; raising its resolution does
not improve that point estimate. Dual-view improves the overall, macro,
RMSE and older-age point estimates relative to both relevant controls.
Subgroup estimates remain descriptive and limited by sample size.

| Candidate − reference | Role | MAE difference | Conditional 95% CI |
| :-- | :-- | --: | :-- |
| Dual-view 320 − letterbox 320 | Primary | −0.1181 | [−0.2516, +0.0082] |
| Letterbox 256 − stretch 256 | Secondary | +0.0497 | [−0.0766, +0.1927] |
| Letterbox 320 − letterbox 256 | Secondary | +0.0059 | [−0.1442, +0.1404] |
| Letterbox 320 − stretch 256 | Secondary | +0.0557 | [−0.0952, +0.1858] |
| Dual-view 320 − stretch 256 | Secondary | −0.0624 | [−0.2094, +0.0917] |

All five intervals cross zero. They use 1,000 paired group-bootstrap draws,
fixed fitted predictions and analysis seed 20260903. They omit training,
checkpoint/configuration selection and seed uncertainty; secondary
comparisons are unadjusted. The earlier 08A **2.7188** is a pooled five-fold
OOF score on a different evaluation population and is not a comparator here.

## Execution and verification

The detached queue ran **08:46:37 → 10:01:59 UTC on 2026-12-11**, then
stopped. Sources and evidence were frozen at `5b9bac7`; documentation-only
commits during the run did not alter the frozen computation. No extra
training seed, historical holdout evaluation or later stage was launched.

| Variant / summary | W&B run | Restored payloads |
| :-- | :-- | --: |
| Stretch control | `9b44322d` | 10 |
| Letterbox 256 | `555249d6` | 10 |
| Letterbox 320 | `d692a52a` | 10 |
| Dual-view 320 | `bb346444` | 10 |
| Numeric summary | `yo4nlvx4` | 8 |

All **48 payloads** match both local and cloud-restored checksums, including
best/last checkpoints, full-state provenance and predictions. All four model
configs, membership, metrics, optimizer updates, schedules and checkpoint
selection were revalidated. **148 historical Git source checks** match their
recorded clean commits. Independent metric formulas and all five grouped
intervals match. The launch had **163 passing tests**, bitwise control
input/model/RNG checks, private crop review and batch-16 GPU preflight.

Local outputs remain in `runs/representation-screen-v1/`; the summary is
restored under `artifacts/restored/yo4nlvx4/`. Git stores aggregate evidence
only. No radiographs were uploaded. The original launch record remains
preserved as historical startup evidence.

## Next scoped experiment

Orie authorized [08D grouped expert-gating screening](../stage08d-gating-protocol.md):
use the saved stretch and dual predictions, without new image training.
Five-fold image confirmation, later fusion and multi-seed robustness require
their separately frozen protocols; this single-fold result does not promote
a model automatically.
