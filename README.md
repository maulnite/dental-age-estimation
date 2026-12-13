<div align="center">

# 🦷 Dental Age Estimation

**Reproducible research on panoramic dental radiographs**  
FKG Universitas Brawijaya × International Islamic University Malaysia

![Research](https://img.shields.io/badge/status-reproduction_in_progress-176B87)
![Evaluation](https://img.shields.io/badge/evaluation-group_aware_OOF-4477AA)
[![W&B](https://img.shields.io/badge/tracking-Weights_%26_Biases-F5C542)](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation)

**[Results](RESULTS.md) · [Research map](docs/research-map.md) · [Comparison protocol](docs/comparison-protocol.md) · [Data contract](docs/data-contract.md) · [Run guide](docs/operations.md) · [Experiment ledger](docs/experiment-ledger.md)**

</div>

---

This repository rebuilds a Kaggle research workflow as a traceable server
pipeline: source data → verified cleaning → frozen grouped splits → training
→ predictions and checkpoints → W&B artifacts → documented results.

The starting point is **21 executed notebooks**, covering scanner shortcuts,
cross-site transfer, imbalanced age regression, pretrained backbones,
dual-view models, ensembles, and Grad-CAM. The original files stay intact;
Git contains their output-free reference copies.

**Active, 2026-12-13:** [Stage 04 CORAL UDA](docs/results/2026-12-13-coral-screen-launch.md)
is running as one detached IIUM → FKG job, seed 20260903. It adds covariance
alignment to the completed style control using 308 unlabeled FKG adaptation
images; 75 disjoint evaluation images stay outside training. Source-only MAE
selects checkpoints. All 358 tests and restored A100 zero-weight parity preflight
pass. First epoch: source MAE **5.9422**, 62 real updates/6 AMP
skips; 540 target exposures cover all 308 adaptation images. The first cloud
checkpoint is verified. **Final target comparisons are pending.** [W&B vep5ww91](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/vep5ww91).

**Latest result, completed 2026-12-12; published 2026-12-13:**
[Stage 04 intensity normalization](docs/results/2026-12-12-normalization-screen.md)
improves primary FKG target macro MAE **6.3763 → 5.1722** against raw;
difference **−1.2041 years**, conditional group interval **[−1.8007, −0.5961]**.
Target overall MAE is **4.0152**, versus raw **5.2965** and style **4.6316**.
There is a source/target tradeoff: IIUM source MAE worsens to **3.5013**
(raw 3.1835; style 3.0714), and the macro-MAE interval versus style crosses
zero. Fifteen epochs, selected epoch 10, **36 min 08 s** end to end.
All **336 pre-execution tests**, A100 preflight, **53 restored payloads /
five finished runs** and independent verification pass. One-seed exploratory
development result; all controls are retained and no method is automatically
promoted. [W&B summary uok31fwh](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/uok31fwh).

![Source learning and target age-bin errors](docs/assets/normalization-screen.svg)

**Preceding result, 2026-12-12:** [Stage 04 photometric style augmentation](docs/results/2026-12-12-style-screen.md)
improves the primary FKG target macro MAE **6.3763 → 5.6879**; difference
**−0.6883 years**, conditional group interval **[−1.0880, −0.2414]**.
Target overall MAE improves **5.2965 → 4.6316**; source MAE is **3.0714**.
Only training brightness/contrast/gamma changes against the saved viable
IIUM control, with seed 20260903 and source-only checkpoint selection fixed.
Nineteen epochs, selected epoch 14, **33 min 38 s** end to end. All **311
pre-execution tests**, A100 preflight, **38 restored payloads / four finished
runs** and independent verification pass. Older-age errors remain large;
this is an exploratory development result with one seed. No subsequent
training is launched. [W&B summary 5293j7yo](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/5293j7yo).

![Source learning and target age-bin errors](docs/assets/style-screen.svg)

**Preceding result, 2026-12-12:** the [IIUM source-only LR intervention](docs/results/2026-12-12-iium-lr-repair.md)
meets both registered recovery criteria. Lowering backbone LR **3e-5 → 3e-6**
with matched controls gives source-validation MAE **3.1835** versus **10.2570**;
prediction SD is **12.4755 years**, with substantial spread at every epoch.
FKG target MAE improves **9.7021 → 5.2965**, while underestimation and older-age
errors remain. Twenty epochs, selected epoch 20, **37 min 47 s** end to end.
All **296 pre-execution tests**, A100 preflight, **37 restored payloads / four
finished runs** and independent verification pass. Single seed 20260903;
source-only selection, previously evaluated target, no historical holdout or
automatic further training. [W&B summary 6qyblmf3](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/6qyblmf3).

![IIUM source learning and recovered prediction spread](docs/assets/iium-lr-repair.svg)

**Preceding result, 2026-12-12:** the [saved-checkpoint cross-site audit](docs/results/2026-12-12-cross-site-collapse-audit.md)
finds that **FP32 inference preserves IIUM's near-constant predictions**.
On a fixed 12-image training panel, feature variation already shrinks in the
late backbone: IIUM-best global pooled SD is **0.754% of pretrained**;
IIUM-last is **0.0475%**. Age buffers/optimizer counters match, gradients
remain connected, and all model states are unchanged by the audit. The
training cause still needs a controlled intervention. All **282 pre-execution
tests**, **1,620 prediction replays**, **192 feature matrices** and **ten
downloaded numeric payloads** verify. Zero new optimizer updates; no rescue,
additional seed or holdout evaluation. [W&B bo6zqusa](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/bo6zqusa).

![Cross-site feature variation audit](docs/assets/cross-site-collapse-audit.svg)

**Preceding result, 2026-12-12:** [source-only cross-site screening](docs/results/2026-12-12-cross-site-screen.md)
completed in **29 min 40 s**. FKG UB → IIUM has source MAE **2.2762** and
target MAE **4.8875**. The reverse model has **near-constant predictions
already on IIUM source validation** (SD 0.00218 years), so its target MAE
9.7021 does not establish a learned model's transfer performance. Both valid
outcomes are retained; the subsequent technical audit above localizes the
representation failure while its training cause remains open.
All **277 pre-launch tests**, preflight and independent reconstruction pass;
**41 restored payloads / four finished cloud runs** verify. Checkpoints were
selected using source validation only. Historical holdout remains excluded;
no extra seed or automatic rescue was launched.
See the [protocol](docs/cross-site-screen-protocol.md) and
[W&B summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ub4ihaxg).

![Source-validation learning and IIUM near-collapse](docs/assets/cross-site-source-learning.svg)

**Preceding result, 2026-12-12:** [matched guarded tail continuation](docs/results/2026-12-12-tail-screen.md)
completed in **28 minutes**. Both five-epoch fold-0 arms finish, but neither
has a safe candidate meeting the ≥0.10-year 45+ improvement threshold.
**Both final models fall back to the unchanged base**: fold-0 MAE **2.5247**,
45+ macro MAE **6.3074**. No collapse occurred; the one tail-improving
mild-tail epoch exceeded the overall-MAE safety limit. All 252 pre-launch
tests and the A100 preflight passed; **59 restored payloads / six finished
cloud runs** verify. Fold-correct CAM panels stay private. No full specialist
CV was launched; the earlier fixed global+dual OOF reference remains 2.6805.
See the [frozen protocol](docs/tail-screen-protocol.md) and
[W&B summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/zq4odem6).

**Preceding result, 2026-12-11:** stage **08F cross-fitted global/dual
fusion** finds small, uncertain gains over fixed 50/50. Logistic MAE is
**2.6788** versus fixed **2.6805**; the primary difference **−0.0017 years**,
conditional grouped CI **[−0.0072,+0.0021]**, crosses zero. Piecewise routing
has the lowest point estimate, **2.6703**, but its interval versus fixed also
crosses zero. All four methods are retained; the simple fixed blend remains
the reference. **20 downloaded JSON rules** replay, independent refits match,
and **50 new/parent payloads / five finished cloud runs** verify. CPU only,
one seed, no image retraining or full-OOF refit.
See the [full report and limits](docs/results/2026-12-11-stage08f-fusion.md),
[frozen protocol](docs/stage08f-fusion-protocol.md) and
[W&B 9sr9nfbm](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/9sr9nfbm).

![Cross-fitted global/dual fusion and conditional intervals](docs/assets/dual-fusion.svg)

**Preceding result, 2026-12-11:** stage **08E matched five-fold
representation CV** reaches OOF MAE **2.6805 years** with fixed 50/50
global ConvNeXt + dual-view fusion. Dual-view alone reaches **2.7528** versus
matched letterbox **2.8728**; the primary difference is **−0.1200 years**,
conditional grouped CI **[−0.2094, −0.0372]**. The fixed blend improves the
global control in every fold; the historical fixed gate does not improve its
overall MAE. All eight new jobs completed, two fold-0 models were reused,
and **141 restored payloads / 15 finished cloud runs** verify. One seed,
**1,727 development images**, no new holdout claim or learned fusion.
See the [full report and limits](docs/results/2026-12-11-representation-fivefold.md),
[frozen protocol](docs/representation-cv-protocol.md) and
[W&B summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/1eu04w0t).

![Five-fold representation and fixed fusion results](docs/assets/representation-fivefold.svg)

**Preceding result, 2026-12-11:** stage **08D expert-gating screening**
reaches sigmoid MAE **2.4935 years**, versus learned constant mixing **2.5127**
and fixed 50/50 **2.4970**. Its primary conditional difference **−0.0192**,
CI **[−0.0549,+0.0179]**, crosses zero; the extra gain over fixed mixing is
only **0.0035 years**. Age-bin gating worsens the mixing controls. All 20
downloaded rules replay, independent scalar searches match, **62 new/parent
payloads** verify, and all six cloud runs finished. CPU only, one training
seed, 345 development fold-0 rows. See the
[full report and limits](docs/results/2026-12-11-stage08d-gating.md) and
[W&B ellzar2c](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ellzar2c).

![Expert gating and conditional comparison intervals](docs/assets/expert-gating.svg)

**Preceding result, 2026-12-11:** stage **08C representation screening** gives
dual-view-320 fold-0 MAE **2.5247 years**, versus stretch **2.5871** and
matched single-view letterbox-320 **2.6428**. Its primary conditional interval
**[−0.2516,+0.0082]** crosses zero. All three new jobs finished 20 epochs,
one verified control was reused, and **48 restored payloads / 148 historical
source checks** pass. This is single-fold screening, separate from the pooled
OOF results below. See the [full report](docs/results/2026-12-11-representation-screen.md)
and [W&B summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/yo4nlvx4).

![Completed representation screening](docs/assets/representation-screen.svg)

**Earlier completed result, 2026-12-10:** stage **08B** completed all six calibration/
stacking/gating methods. The predeclared **logistic gate** reaches OOF MAE
**2.7459 years**, versus fixed 50/50 **2.7593**; primary difference **−0.0133**,
conditional 95% CI **[−0.0229, −0.0047]**. It improves MAE in all five folds,
but none of the new methods beats the existing three-model simplex **2.7188**.
HGB stackers worsen aggregate MAE; affine calibration trades higher overall
MAE for lower older-age error. All **30 saved meta rules** replay correctly,
independent training-fold refits match, and **79 new/parent payload hashes**
verify. CPU only, no new image training or seed. See the
[full report and limits](docs/results/2026-12-10-stage08b-smart.md).

![Smart stacking and predicted-age gate results](docs/assets/stage08b-smart.svg)

The [preceding three-model simplex branch](docs/results/2026-12-10-stage08a-three-model.md)
reached MAE **2.7188**, with lower RMSE/macro/composite point estimates than the
pair. Its primary interval versus the matched step-0.05 pair crosses zero;
fold 3 worsens. All results remain conditional development estimates.

The [preceding two-model cross-fitting branch](docs/results/2026-12-10-stage08a-crossfit.md)
reached MAE **2.7478** (MAE objective) and **2.7516** (MAE/macro composite).
Its small gains over fixed 50/50 have conditional intervals crossing zero.

The [preceding fixed-blend/complementarity branch](docs/results/2026-12-10-stage08a-fixed.md)
remains preserved: fixed 50/50 MAE **2.7593**, RMSE **4.1171**, macro MAE **3.5520**,
with a small gain over DINOv3 whose conditional CI crosses zero.

**Preceding matched base-model result:** the low-LR five-fold study is
complete. ConvNeXt-Tiny DINOv3 achieves pooled OOF MAE **2.8154 years** versus
ImageNet **3.0250**, covering the same **1,727 development images** with seed
**20260903**. DINOv3 has lower MAE in every fold; ImageNet has lower 45+ macro
MAE. All 13 model/OOF/summary bundles are cloud-restored and verified. See the
[full results and limits](docs/results/2026-12-10-convnext-lr-fivefold.md).

**Earlier common-recipe comparison:** the complete six-backbone study finished
on 2026-12-07.
ConvNeXt-Tiny ImageNet achieved the lowest pooled OOF MAE, **2.8927 years**, on
**1,727 development images** across five frozen folds. EfficientNet-B0 remains
at **3.0336**; the native DINOv3 variants performed poorly under the shared recipe.
The historical holdout was excluded. Open **[RESULTS.md](RESULTS.md)** for all
six models, separate probe/diagnostic results, and verified artifact locations.

![Completed six-backbone development comparison](docs/assets/backbone-study-oof.svg)

The [complete backbone study](docs/results/2026-12-07-backbone-study.md) covers
six frozen probes, 30 native fold results (five baseline folds reused), and
four head/target diagnostics, all with training seed **20260903**. All 35 new
jobs completed; the controller has exited. Checkpoints and numerical bundles
are backed up in private W&B. Screening summarizes the same fold-0 runs;
multi-seed remains deferred to later fine-tuning robustness. Other research
branches follow separately.

New server experiments follow a [common comparison protocol](docs/comparison-protocol.md).
Historical notebooks supply the methods; historical recipes and scores remain
separate. See the [execution guide](docs/backbone-execution.md) for the frozen
sources, compatibility exceptions, background status and recovery commands.

**DINOv3 audit, 2026-12-10:** saved checkpoints show representation collapse
under the shared recipe. Matched 32-update training-only checks implicate
backbone LR 2e-4; lowering it to 3e-5 preserves much more feature variation.
The audit itself adds no validation score.
See the [audit report and controls](docs/results/2026-12-10-dinov3-collapse-audit.md).

**Controlled LR follow-up completed, 2026-12-10:** lowering backbone LR to
**3e-5** with unchanged head LR **2e-4** and standardized head/target avoids
DINOv3's constant-output failure on fold 0: MAE **10.2005 → 2.5871 years**.
ImageNet worsens under the same intervention: **2.7140 → 3.0140**. Both runs
and the final W&B summary finished; five restored bundles / 43 payload hashes
match, including the reused controls. See the [full results and limits](docs/results/2026-12-10-convnext-lr-followup.md).
These single-fold results remain separate from the completed OOF comparison;
the completed low-LR five-fold result is reported above.

**Five-fold continuation completed, 2026-12-10:** all **eight new jobs**
finished, with both verified fold-0 results reused unchanged. The controller
exited normally at 09:01:48 UTC. Two complete OOF artifacts and the
[final W&B comparison](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/ibxdjuez)
are backed up: **13 restored bundles / 126 payload hashes match**, including
the reused models. The [frozen protocol](docs/convnext-lr-cv-protocol.md) preserves
this separate tuned family. Stage 08A's fixed and learned-weight branches and
08B subsequently completed; multi-seed work remains deferred.

## Research snapshot

![Cohort age distribution and frozen development folds](docs/assets/cohort-overview.svg)

| Cohort / result | Historical notebook evidence |
| :-- | :-- |
| Raw → CLEAN V2 → CLEAN V3 | 2,123 → 2,024 → 2,015 images |
| Development / historical holdout | 1,727 / 288 images |
| Global ConvNeXt blend, development OOF | MAE ≈ **2.8902 years** |
| Global + dual-view blend, development OOF | MAE ≈ **2.7986 years** |
| Frozen EfficientNet, historical holdout | MAE **3.232 years**, 95% CI [2.842, 3.662] |

These are **historical model results**. The 07B/08E MAEs were recomputed from
original OOF CSVs recovered from Kaggle; the corresponding model training has
not yet been rerun here. The 15 checkpoint files from 08G.1 were also recovered
and backed up. See the [recovery report](docs/legacy-recovery.md).
The historical holdout was already evaluated in Notebook 06. The default
server workflow stays on development data. See the [evaluation contract](docs/data-contract.md)
before comparing scores or making confirmatory claims.

## Repository layout

```text
configs/              Explicit data, training, and W&B configuration
src/dental_age/       Server pipeline
scripts/              Setup and provenance utilities
tests/                Data leakage and pipeline checks
docs/                 Research map, protocol, results, operating guide
notebooks/archive/    Sanitized historical notebook references
data/                 Local source data and split manifests      [ignored]
runs/                 Per-run configs, predictions, checkpoints  [ignored]
artifacts/            Recovered weights, verified restores, caches [ignored]
reference-notebook/   Unmodified original Kaggle notebooks       [ignored]
```

## Tracking from the beginning

Server runs use the research account's workspace:

- Entity: `orieabyanm-brawijaya-university`
- Project: `orie-dental-age-estimation`
- Separate groups and unique run IDs distinguish server stages.

The notebook destination was `rizalespeub-brawijaya-university` with the same
project name. Its API returned 403 for the new account; Orie authorized the
new workspace on 2026-12-07. Historical notebook evidence stays in the research
map; legacy cloud runs/artifacts have not been recovered.

Training must record its resolved config, Git revision, data/split digests,
seed, environment, epoch metrics, predictions, and checkpoint checksums.
Model artifacts provide a remote backup. Raw radiographs stay on the server.

## Start here

The server implements verified data preparation, five-fold baseline/backbone
studies, controlled low-LR follow-ups, cross-fitted ensembles and detached
representation screening. Remaining historical branches are mapped in the
research plan and require their own frozen comparison protocols.

```bash
# Use the prepared project environment on this server.
# One-time login; skip when the project credential already exists.
.venv/bin/python scripts/login_wandb.py
.venv/bin/python -m pytest -q
.venv/bin/python -m dental_age.cli train --smoke
# Inspect the completed study; no training is repeated.
.venv/bin/python scripts/status_baseline_cv.py
```

For a fresh dataset, source access, immutable download provenance, and manifest
preparation or training, follow the [run guide](docs/operations.md). The current HF profile
returns 404 for the supplied dataset; the initial audit uses the original
notebooks' Kaggle source and records this deviation explicitly.

| Server milestone | State |
| :-- | :-- |
| 21 notebook references + original SHA-256 provenance | Archived; original files preserved |
| Raw file hashes and image decoding | 2,123 / 2,123 verified |
| CLEAN V3 and grouped development split | 2,015 images; 1,727 development; leakage 0 |
| Cloud W&B access | Private project active; audit and GPU smoke runs finished online |
| Historical recovery | 07B/08E OOF + 15 checkpoint files from 08G.1; all 1,727 development folds confirmed |
| Checkpoint recovery | Five model bundles + OOF bundle restored; all listed checksums matched |
| Validation checks | 149 local tests passed; optional CI template in `ci/` |
| Scientific baseline | Five-fold EfficientNet-B0: pooled OOF MAE **3.034 years**, 1,727 images |
| Full historical experiment suite | Research map complete; remaining stages await their ports |

Each development image has one OOF prediction; each fold's validation MAE also
selects its checkpoint. This remains a development estimate. The model recipe
differs from historical 07B, whose recovered scores are reported separately.
See the [five-fold report](docs/results/2026-12-07-baseline-fivefold.md) for the
configuration, subgroup errors, execution amendment, and artifact references.

This is research software. Dataset access and redistribution follow the
source institutions' permissions; no dataset or license grant is bundled here.
