# Controlled ConvNeXt backbone learning-rate follow-up

Orie authorized the two proposed fold-0 runs on **2026-12-10**, following the
[completed collapse audit](results/2026-12-10-dinov3-collapse-audit.md). This is
a separate exploratory family, `convnext-lr-followup-v1`, not an amendment to
the completed native-head OOF ranking. The historical 07B recipe is context;
this follow-up tests one controlled intervention rather than replaying all
historical settings.

**Completed 2026-12-10, 06:54 UTC:** both runs and final summary are finished
and cloud-restored. DINOv3 MAE is **2.5871**, ImageNet **3.0140**; see the
[verified results and interpretation](results/2026-12-10-convnext-lr-followup.md).
The controller has exited. The specification and original controls below
remain unchanged.

## Frozen comparison

| Factor | Existing diagnostic controls | Two new runs |
| :-- | :-- | :-- |
| Models | ConvNeXt-Tiny DINOv3 and ImageNet | Same adapters and pinned weights |
| Backbone LR | 2e-4 | **3e-5** |
| External head LR | 2e-4 | **2e-4**, unchanged |
| Head / target | LN → dropout 0.2 → zero-initialized linear; training-age mean/std | Unchanged |
| Population / fold | 1,382 train; 345 fold-0 validation; historical holdout excluded | Unchanged frozen development membership |
| Training seed | 20260903 | Same seed; no replicas |
| Inputs | RGB 256 H × 512 W, ImageNet normalization, baseline mild augmentation | Same verified pixel cache and transforms |
| Loss | Raw-age Huber delta 5 / training-age std², equivalent to standardized Huber | Unchanged |
| Optimizer | AdamW, weight decay 1e-4 on all parameters, clip norm 5 | Same, split into explicit backbone/head groups |
| Schedule | CosineAnnealingLR, 20 epochs, absolute floor 1e-6 | Same scheduler applied to each group |
| Selection | Validation MAE, improvement >1e-4, patience 5 | Unchanged |
| Batch / execution | Physical batch 16, no accumulation/LDS, two workers, FP16 AMP | Unchanged; CPU threads 4, CUDA allocator cap 20% |

The cosine floor is **absolute 1e-6 for both groups**, matching the original
scheduler definition. The backbone/head LR ratio therefore approaches 1 at
epoch 20; it is not held fixed. Native pooling and normalization remain in
the backbone group; only the external standardized head belongs to the head
group. No new no-decay exceptions are introduced for biases or normalization.

The DINOv3 control is run `153da947` (fold-0 MAE 10.2005); ImageNet control
is `5c2d6732` (MAE 2.7140). Both completed, restored artifacts and their checksum
manifests are pinned in [the configuration](../configs/convnext-lr-followup.yaml).
Their original configs, metrics, source hashes and membership are revalidated.
ImageNet uses torchvision and DINOv3 uses timm, as in the previous family.
Within-model LR comparisons isolate LR more directly than comparing pretraining
across libraries.

## Checks before scientific training

The old study's 22 source hashes, policy, data, environment, weight and cache
guards must still pass. The separate trainer copies the completed diagnostic
computation. A test verifies the epoch-loop AST remains identical after removing
three additional observation fields (head LR, validation prediction std and
number of unique predictions). These observations consume no RNG and do not
alter checkpoint selection, stopping or training.

One-group and equal-LR two-group AdamW computations must have bitwise-identical
parameters, buffers and optimizer moments, matching dropout RNG and cosine
schedules. CPU checks span the full 20-step cosine trajectory. Real batch-16
CUDA AMP checks cover both model adapters, six attempts per arm and at least
two real updates per arm. Separate lower-LR checks require two real updates
(at most 16 attempts), finite weights, changes in both parameter groups, and
bitwise checkpoint-restored predictions. These small technical checks produce
no validation ranking; temporary model files are removed. Their aggregate W&B
bundle is downloaded and checksum-verified before training can launch.

The scientific specification is finalized with the verified preflight report
hash and committed before launch. All existing shared dependencies remain in
place. No completed scientific trainer or run is edited.

**Passed:** [preflight 0e653780](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/0e653780),
source `9da7d6b`; [verified report](../configs/convnext-lr-preflight.json).
Both real models passed bitwise equal-LR parity (five DINOv3 and four ImageNet
real updates per arm), two lower-LR updates, both-group weight changes and
checkpoint restoration. All three cloud payload checksums match. The full local
suite passed 72 tests. This technical evidence provides no validation score.

## Execution and recovery

The queue [launched in the background](results/2026-12-10-convnext-lr-launch.md)
on 2026-12-10 from clean Git `4646b70`. DINOv3 run
[9b44322d](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/9b44322d)
finished first; ImageNet run
[a36f8639](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/a36f8639)
followed automatically. Both model bundles and the final summary were restored
and verified. Inspect status below; the completed queue cannot be relaunched.

```bash
# Historical launch command; this completed family refuses duplicate execution.
.venv/bin/python scripts/launch_convnext_lr.py
# Read local durable status; no training or network calls.
.venv/bin/python scripts/status_convnext_lr.py
```

The launcher creates a new Linux session with detached, file-backed stdout
and stderr. An exclusive controller lock, PID plus process-start identity,
and launch/protocol receipts prevent duplicate execution. Every child starts
only after source guards pass and Git is clean. The controller checksums and
downloads each completed W&B model bundle before starting the next job. A final
aggregate artifact compares both new runs with their original matched controls;
it also receives a cloud restore check.

```text
runs/convnext-lr-followup-v1/                     [ignored]
├── launch.json / protocol.json / status.json
├── controller.log / logs/
├── jobs/lower-lr-convnext_tiny_dinov3-f0/
├── jobs/lower-lr-convnext_tiny_imagenet-f0/
└── aggregate/                                  Completed comparison and lineage
artifacts/restored/<run-id>/                     Verified cloud bundles [ignored]
```

Each job records its resolved configuration, Git state, environment, data and
split hashes, training-only standardization, pinned weights, named optimizer
groups, epoch metrics/updates/AMP skips, best and last checkpoints, subgroup
metrics, numeric validation predictions and checksums. W&B starts before model
training and links the old diagnostic artifact. Images are never uploaded.

Incomplete jobs are preserved and stop the queue; they are not silently
overwritten or retrained. Inspect durable status and logs before explicitly
recovering a failure. A completed, fully verified job may be reused on controller
restart with the same frozen spec; partial aggregate recovery needs inspection.

## Interpretation and stopping this scope

Assess whether DINOv3 avoids the former constant-output collapse and compare
MAE, RMSE, macro MAE, age/source subgroups and 45+ tail errors against its own
control. Prediction std is a diagnostic, not a checkpoint-selection criterion
or proof of useful features. The final summary retains failed or unfavorable
results. There is no automatic rescue sweep.

These two validation-selected fold-0 results cannot establish five-fold OOF
performance, seed robustness, or an untouched test estimate. They were proposed
after inspecting earlier development results. A useful stable result may justify
a separately frozen five-fold comparison, then stage 08A. Neither that extension,
multi-seed robustness nor stage-08 training launches automatically here.
