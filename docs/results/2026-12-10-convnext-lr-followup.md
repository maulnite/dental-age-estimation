# Controlled ConvNeXt LR follow-up — completed

**Both fold-0 runs finished and verified at 2026-12-10 06:54 UTC.** Lowering
backbone LR from 2e-4 to 3e-5, with the standardized head/target and head LR
2e-4 unchanged, avoids the DINOv3 constant-output failure in this run. Its
validation MAE improves from **10.2005 to 2.5871 years**. ImageNet becomes
worse under the same intervention: **2.7140 to 3.0140 years**.

**[W&B summary](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/3a785661) · [Frozen protocol](../convnext-lr-followup.md) · [Aggregate verification](convnext-lr-followup-verification.json) · [Launch snapshot](2026-12-10-convnext-lr-launch.md)**

![Fold-0 matched backbone LR intervention](../assets/convnext-lr-followup.svg)

## Results and interpretation

All four rows use the same **1,382 training / 345 validation images**, frozen
development fold 0 and training seed **20260903**. Existing equal-LR controls
are reused without edits. These validation-selected, single-fold results are
separate from the completed native-head five-fold OOF ranking.

| ConvNeXt-Tiny pretraining | Backbone LR | MAE | RMSE | Macro MAE | 45+ macro MAE | Best / completed epoch |
| :-- | --: | --: | --: | --: | --: | :-- |
| DINOv3, existing control | 2e-4 | 10.2005 | 14.1793 | 18.7220 | 34.9252 | 6 / 11 |
| **DINOv3, follow-up** | **3e-5** | **2.5871** | **3.7822** | **3.6212** | **7.1307** | **18 / 20** |
| ImageNet, existing control | 2e-4 | 2.7140 | 3.9006 | 3.6618 | 7.0988 | 12 / 17 |
| ImageNet, follow-up | 3e-5 | 3.0140 | 4.3336 | 3.8758 | 7.1337 | 13 / 18 |

DINOv3's within-model MAE change is **−7.6133 years**; ImageNet's is
**+0.3001 years**. The opposite directions show that lowering backbone LR is
not a universal improvement for these pretrained initializations. The two new
low-LR recipes differ by **0.4269 years** in DINOv3's favor on this fold. The
existing ImageNet control has slightly lower 45+ macro MAE than either new run;
DINOv3 is not superior on every metric.

The DINOv3 selected checkpoint has prediction std **12.7878 years** and **336
unique predictions** across 345 validation images. Its predictions remain
variable at every one of the 20 epoch evaluations: minimum std **11.6287**,
minimum **327** unique predictions. The old control has exactly one unique
prediction. This demonstrates removal of the observed constant-output failure
throughout this training trajectory; it is not a new layer-by-layer feature
audit or proof of stability under every seed or fold.

The intervention retains the same model adapters, pinned pretrained bytes,
training-only standardization, preprocessing/augmentation, sampling, batch,
loss, weight decay, clipping, cosine schedule and MAE selection. Before launch,
equal-LR one/two-group optimizers passed bitwise computation, RNG, moment and
scheduler parity checks. The shared absolute cosine floor stays 1e-6 in both
groups, so their LR ratio changes during annealing. See the protocol for all
controls and the torchvision/timm adapter distinction.

## Execution and provenance

| New run | DINOv3 | ImageNet |
| :-- | :-- | :-- |
| W&B | [9b44322d](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/9b44322d) | [a36f8639](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/a36f8639) |
| Clean training Git | `4646b70` | `a861893` |
| Real optimizer updates | 1,735 | 1,564 |
| AMP skips | 5 | 2 |
| Stop | Maximum 20 epochs | Patience 5 after epoch 13, stopped at 18 |
| Sum of epoch train/validation timers | 188.6 seconds | 171.4 seconds |
| Job wall time through restore verification | 8 min 47 s | 8 min 2 s |

The entire detached queue took **17 min 24 s**, including artifact upload,
checksums, model downloads, verification and final aggregation. Epoch timers
exclude checkpoint serialization/upload and final artifact work; they should
not be presented as complete wall time. Both runs use identical pinned
scientific source hashes; the later Git commit only adds launch documentation.
No shared packages changed. The controller exited normally and no project GPU
training process remains. Other users' GPU processes were preserved.

The final verification independently checked:

- Both resolved configurations, clean provenance and the original/follow-up
  source, environment, policy, data and pretrained-input guards.
- Exact 345-image frozen validation membership and labels, training-only dummy
  predictions, recomputed metrics, two-group cosine schedules, checkpoint
  selection and early stopping. NumPy MAE/RMSE also match independently.
- Both new model bundles, both reused diagnostic control bundles and the final
  summary: **five restored bundles / 43 payload SHA-256 checks match**. Of these,
  the new models and summary account for **25** verified payloads.
- Aggregate comparison CSV values match the recomputed metrics. Both new model
  runs and summary run are remotely `finished`. The 72-test suite passed before
  launch; no scientific implementation changed afterward.

The historical holdout was never loaded for scoring. No radiographs were
uploaded or committed; only aggregate evidence is published here.

## Files and next decision

```text
runs/convnext-lr-followup-v1/
├── status.json / protocol.json / launch.json
├── jobs/lower-lr-convnext_tiny_dinov3-f0/
├── jobs/lower-lr-convnext_tiny_imagenet-f0/
└── aggregate/                 comparison.csv, report.md, lineage, checksums
artifacts/restored/9b44322d/    Ten verified model payloads
artifacts/restored/a36f8639/    Ten verified model payloads
artifacts/restored/3a785661/    Five verified summary payloads
```

The result justifies considering a separately frozen five-fold follow-up
before stage 08A. Reusing the two validated fold-0 runs in a matched low-LR
five-fold extension would require **eight additional fold jobs**, with no
extra training seeds. At this fold-0 reporting milestone, the extension had
not yet launched; see the subsequent continuation note below. Any decision to
use a different ImageNet recipe as an ensemble member must explicitly record
that recipe choice and its development selection.

This family was motivated by earlier development results and inspected only
one fold/seed. It does not establish a five-fold winner, seed robustness, an
untouched test estimate, or an exact reproduction of historical 07B's recipe.

**Subsequent continuation, 2026-12-10:** Orie authorized the eight remaining
matched low-LR fold jobs. Both fold-0 results were revalidated and reused
unchanged. The [separately frozen five-fold queue](../convnext-lr-cv-protocol.md)
subsequently completed. Its [full five-fold report](2026-12-10-convnext-lr-fivefold.md)
records DINOv3 OOF MAE 2.8154 and ImageNet 3.0250. This report preserves the
earlier fold-0 findings and decision.
