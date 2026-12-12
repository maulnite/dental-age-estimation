# IIUM source-only LR intervention — completed

**The lower-backbone-LR run meets both registered source-recovery criteria.**
IIUM source-validation MAE improves from **10.2570 to 3.1835 years**;
prediction SD rises from **0.002176 to 12.4755 years**. On the previously
evaluated FKG subset, target MAE improves from **9.7021 to 5.2965 years**.
Target underestimation and older-age errors remain substantial.

The one registered change is backbone LR **3e-5 → 3e-6**, with the original
trainer, head LR 2e-4, data, initialization, seed **20260903** and selection
rules unchanged. The failed control is retained. These results support LR
sensitivity under this recipe; they do not establish a universal optimum or
the full internal mechanism of the earlier representation failure.

**[Frozen protocol](../iium-lr-repair-protocol.md) ·
[Launch witness](2026-12-12-iium-lr-repair-launch.md) ·
[Independent proof](iium-lr-repair-verification.json) ·
[W&B summary 6qyblmf3](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/6qyblmf3) ·
[Model vvse0sii](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/vvse0sii)**

![IIUM source learning and prediction spread](../assets/iium-lr-repair.svg)

## Selected-checkpoint results

Training uses **1,074 IIUM images**, source folds 1–4. Source-validation MAE
on **270 IIUM fold-0 images** alone selects epoch **20**, after all 20 planned
epochs. Only afterwards is the same **75-image FKG UB fold-0 subset** scored.
Those target images were already evaluated in the original screen.

| Population | N | Control MAE | New MAE | Control prediction SD | New prediction SD |
| :-- | --: | --: | --: | --: | --: |
| IIUM source validation | 270 | 10.2570 | **3.1835** | 0.002176 | **12.4755** |
| FKG UB target | 75 | 9.7021 | **5.2965** | 0.002150 | **9.6026** |

Values are years. Both predeclared descriptive guards pass: source prediction
SD ≥1 year and source MAE ≥0.5 years better than the source-training median.
The actual gain against that median predictor is **7.1309 years**
(baseline MAE 10.3144). These guards did not alter checkpoint selection.

Across every completed new epoch, source prediction SD stays between
**10.7090 and 13.9031 years**. No near-constant output epoch is observed.
This verifies useful output behavior; a new internal feature-trace audit
was not performed in this status check.

| New model measure | IIUM source validation | FKG UB target |
| :-- | --: | --: |
| Macro age-bin MAE | 3.9845 | 6.3763 |
| Bias, prediction − age | −0.6833 | **−4.2754** |
| R² | 0.8800 | 0.6886 |
| 45+ macro MAE | 7.8059 | **13.8801** |
| Within 5 years | 80.37% | 64.00% |

FKG target bias is more negative than the failed control's −1.5367 years,
despite much lower overall error. Its 30–45 and 45–60 bins have MAEs
**11.5748** and **13.8801** years (nine images each). No 60+ FKG target cases
are present. On common observed age bins, source MAE is **3.0179** (262
IIUM images) and target MAE **5.2965** (75 FKG images). These are different
populations; their gap does not isolate a causal scanner/site effect.

## Registered paired comparisons

New minus saved control; negative favors the new state. Whole-group paired
bootstrap, 1,000 draws; macro comparisons retain 998 complete-bin draws.

| Population / metric | Role | Difference, years | Conditional 95% interval |
| :-- | :-- | --: | :-- |
| Source-validation MAE | **Primary** | **−7.0735** | **[−8.2144, −6.0034]** |
| Source-validation macro MAE | Secondary | −14.9395 | [−15.9401, −13.7689] |
| Target MAE | Secondary | −4.4056 | [−6.3909, −2.6483] |
| Target macro MAE | Secondary | −7.3599 | [−8.5967, −6.0792] |

All intervals are conditional, exploratory and unadjusted. They omit training,
seed, checkpoint/pipeline selection and adaptive follow-up uncertainty. This
single-seed intervention follows inspection of the failed run. Its same-site
validation and previously evaluated target remain development estimates,
separate from mixed-site full OOF or a new external test.

## Execution and verification

The controller completed at **17:13:09 UTC, 2026-12-12** (**00:13:09 WIB,
2026-12-13**), **37 minutes 47 seconds** after starting. Both the controller
and training worker have exited normally; no next training job was launched.

The new job has **1,354 successful optimizer updates / six AMP skips**.
All skips occur at epoch 1; each later epoch has 68 successful updates and
zero skips. The control stopped after six epochs with 406 updates/two skips.
Both had the same maximum 20-epoch budget and patience 5. Their realized
epoch/update counts differ with the trajectories and stopping decisions;
this is not a comparison at equal realized compute.

All **296 pre-execution tests** and the A100 preflight passed. The automatic
independent verifier reconstructs all **20 epoch metrics**, stopping/selection,
LR schedules, source statistics/partition metadata, checkpoint buffers and
AdamW counters, source/target/common-bin/subgroup metrics, four paired
comparisons and both recovery guards. Source and serialized target replay
checks passed during model export. The selected checkpoint is immutable
through target evaluation; selection did not use target labels.

All **37 local/downloaded payloads** pass their hashes, and all **four cloud
runs** are finished: preflight `ilsw2nuc` (3), reused control `gjk9bhnb` (15),
new model `vvse0sii` (15), comparative summary `6qyblmf3` (4). This status
check rehashed both copies of every payload and rechecked cloud states.
Scientific computation started from clean **`c535848`**; all source/config,
manifest, original-weight and artifact pins remain preserved. The public
proof is an exact aggregate-only copy of the automatic verification.

Outputs: `runs/iium-lr-repair-v1/`; downloaded artifacts:
`artifacts/restored/{ilsw2nuc,gjk9bhnb,vvse0sii,6qyblmf3}/`. No radiographs
were uploaded and no patient-level artifacts are committed. No historical
holdout, extra seed, full CV or subsequent training suite was launched.

## Next research question

This run supplies a viable source-only IIUM control for a separately frozen
domain-robustness comparison inspired by Notebook 04. The remaining target
gap and older-age underestimation motivate that question. Preserve the
3e-6 source-only recipe and target-label-access policy in any matched control;
do not silently retune it from target results. No adaptation is implemented
or launched by this completion report.
