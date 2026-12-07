# Historical artifact recovery

On 2026-12-07, original Kaggle outputs were recovered for the three key stages
below. These are historical model outputs, not new server training. The
recovery run and its artifact are in the new private W&B workspace:

[Recovery run 6nxd8ca4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/6nxd8ca4)
· [Full aggregate verification](recovery-verification.json)

| Source | Recovered evidence | Verification |
| :-- | :-- | :-- |
| [07B](https://www.kaggle.com/code/orieabyanmaulana/07b-5fold-backbone-pretraining-confirmation) | Three-model OOF predictions, histories, score tables | 5,181 predictions; 1,727 unique images; model MAEs recomputed |
| [08E](https://www.kaggle.com/code/orieabyanmaulana/08e-5fold-dualview-fixed-ageaware-moe-wandb) | Global/dual combined OOF, individual predictions, fold tables | 1,727 images; global/dual 50/50 MAE recomputed as 2.7986143061 |
| [08G.1](https://www.kaggle.com/code/orieabyanmaulana/08g1-staged-tail-specialization-guardrails-gradcam) | 15 checkpoint files, predictions, histories, guardrail results | All 15 checkpoint ZIP archives passed CRC; SHA-256 recorded |

The 08G.1 checkpoint set contains 5 base models, 5 specialist candidates, and
5 final accepted models. All final filenames select the base fallback, matching
the recorded 0/5 specialist acceptance outcome. Recovery preserves these
distinctions rather than treating all saved models as successful specialists.

## Exact development membership confirmed

The recovered 07B OOF map was compared with the server development manifest:

- 1,727 images shared; zero server-only or historical-only images.
- Zero differences in CV fold, source, age, or near-duplicate group ID.
- Recovered 08E uses the same 1,727 images and fold assignment as 07B.
- Frozen server manifest SHA-256:
  `375169d0dfd5dee6589bfcdf18cd5d40aca0ea96cff35ca395bc03b7c1d65e43`.

The original server audit initially marked the split as reconstructed because
the historical files had not yet been recovered. Its immutable provenance
artifact is retained. The verification report provides the later confirmation
without rewriting those files or changing the baseline training cohort.

## Recomputed historical MAE

| Model / fixed blend | OOF images | MAE (years) |
| :-- | --: | --: |
| EfficientNet-B0, 07B recipe | 1,727 | 4.1935 |
| ImageNet ConvNeXt-Tiny | 1,727 | 3.0293 |
| DINOv3 ConvNeXt-Tiny | 1,727 | 2.9891 |
| Equal global ConvNeXt blend | 1,727 | 2.8902 |
| Standard dual-view | 1,727 | 2.8841 |
| Equal global + dual blend | 1,727 | 2.7986 |
| Fixed age-aware MoE | 1,727 | 2.8460 |

The verification JSON names 30+ historical and 45+ server tail diagnostics
separately. Recovering these scores does not establish that the corresponding
training was rerun on this server.

## Versioned backup

W&B artifact:
`orieabyanm-brawijaya-university/orie-dental-age-estimation/historical-kaggle-recovery-20261207:v0`.

The bundle contains 105 source/output files plus its checksum manifest:
numeric tables, JSON summaries, 15 checkpoints, and three output-free notebook
references. Radiographs and Grad-CAM images were excluded. Core source hashes
for 17 OOF/checkpoint files match the remote checksum manifest. A final
historical fold-0 checkpoint was downloaded from W&B and its SHA-256 matched
the original recovered bytes.

The Kaggle download used the latest available outputs; exact retrieved bytes
are identified by SHA-256 in the report. A historical kernel version number
was not recovered. Local copies remain under `artifacts/recovered-kaggle/` and
are ignored by Git. Additional historical stages have not yet been recovered.

## Repeat the recovery

Use a fresh destination when preserving an additional snapshot. These are the
commands used for the initial recovery:

```bash
kaggle-orie kernels output orieabyanmaulana/07b-5fold-backbone-pretraining-confirmation \
  -p artifacts/recovered-kaggle/07b --file-pattern '.*\.(csv|json)$' --page-size 200 -q
kaggle-orie kernels output orieabyanmaulana/08e-5fold-dualview-fixed-ageaware-moe-wandb \
  -p artifacts/recovered-kaggle/08e --file-pattern '.*\.(csv|json)$' --page-size 200 -q
kaggle-orie kernels output orieabyanmaulana/08g1-staged-tail-specialization-guardrails-gradcam \
  -p artifacts/recovered-kaggle/08g1 --file-pattern '.*\.(csv|json|pt|pth)$' --page-size 200 -q
.venv/bin/python scripts/verify_legacy.py
.venv/bin/python scripts/publish_recovery.py
```

The verifier refuses split mismatches. Publication rechecks frozen source
hashes and refuses changed inputs. To restore the versioned cloud bundle:

```bash
.venv/bin/python scripts/restore_run.py 6nxd8ca4
```
