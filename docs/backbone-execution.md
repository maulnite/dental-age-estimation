# Running the single-seed backbone study

**Completed 2026-12-07 at 23:17 UTC.** All 35 new jobs and five reused baseline folds are complete. See the [final report](results/2026-12-07-backbone-study.md); the commands below also inspect the completed study.

The [backbone plan](backbone-study-plan.md) is implemented by a durable suite
controller. It reuses five verified EfficientNet runs, runs six frozen probes,
trains 25 new native-head folds and four head/target diagnostics, and publishes
separate model OOF and final study bundles. The initial training seed is
**20260903** throughout. No additional seeds, ensembles, domain adaptation,
or dual-view jobs are in this queue.

The frozen specification is [`configs/backbone-study.yaml`](../configs/backbone-study.yaml).
[Preflight evidence](../configs/backbone-preflight.json) records all ten passed
real-batch CUDA cases, baseline computation parity, and verified W&B restore
([run 2edwsape](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/2edwsape)).
Peak allocation was 3.17 GiB. All 55 tests passed; a separate full trainer smoke
([run 5dab7b71](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/5dab7b71))
verified epoch logging and checkpoint/final-bundle publication. Its metrics are
technical checks and do not enter the study tables. The
[baseline reuse audit](../configs/backbone-baseline-reuse.json) covers all five
completed folds and their restored bundles.

Execution revision 2 fixes CSV precision for frozen probes. The first launch
stopped after its completed EfficientNet probe: pandas' float32 CSV formatting
changed read-back tail metrics by about 0.0000002 years, which correctly
failed the strict numerical guard. The original execution specification,
local attempt, and cloud bundle `629ccd82` are preserved. The revised spec
pins that bundle, feature-cache SHA and fitted Ridge pipeline; recovery
recomputes the exact original predictions without fitting or GPU work, writes
full-precision CSV, and publishes a new bundle with original-artifact lineage.
Future probes use the same checked CSV round-trip. All 56 tests pass after
this correction. No backbone, preprocessing, loss, optimizer, split, seed or
GPU computation changed; the passed GPU preflight remains applicable.

## Launch and inspect

Run from this project root using its existing `.venv`:

```bash
.venv/bin/python scripts/launch_backbone_study.py
.venv/bin/python scripts/status_backbone_study.py
.venv/bin/python scripts/status_backbone_study.py --json
```

The launcher uses a detached process session, closed standard input, and
file-backed output. It returns without waiting for the study. No open terminal,
PTY, notebook, or assistant tool session is needed for continued execution.
The receipt records the controller PID and Linux process start ticks; status
checks both to avoid confusing a reused PID with the research process.

```text
runs/backbone-study-single-seed-v1/
├── launch.json                  Detached process identity and launch Git
├── controller.log              Durable parent output/tracebacks
├── controller.lock             Exclusive controller lock
├── protocol.json               Frozen study specification and SHA-256
├── status.json                 Atomic live state, active PID, job results
├── logs/<job-id>.log            Separate stdout/stderr for every child job
├── logs/restore-<run-id>.log     Cloud backup/restore evidence
├── jobs/<job-id>/               Config, provenance, metrics, model/predictions
├── aggregates/<model-id>/       Complete, validated five-fold model OOF
└── aggregate/                   Cross-model tables, grouped bootstrap, report
```

Status inspection reads JSON/CSV and `/proc` without importing Torch or
starting a W&B run. It shows feature extraction progress or the last completed
epoch, validation MAE, optimizer updates, W&B URL, and active log location.
All data, model weights, logs, caches, and restores remain inside this project.

## Execution and recovery rules

- One child uses the GPU at a time. Each model's frozen probe precedes that
  model's native-head folds. The probes and folds are interleaved by model;
  all six models are included regardless of intermediate scores. Four
  diagnostic jobs follow the full primary matrix.
- Frozen sources, policy, data manifest, checkpoint hashes, environment,
  single seed, and clean Git are checked before new work. Existing raw
  baseline trainer/metric/config files remain intact.
- The old EfficientNet factory and new adapter must produce identical initial
  state tensors and CPU RNG state; the training epoch-loop AST is unchanged.
  Every pretrained native model and all four diagnostic adapters must pass a
  real batch-16 CUDA forward/backward/update and checkpoint restore test.
- Complete jobs are validated against their resolved configs, numeric
  predictions, checkpoint-selection history, and SHA-256 manifests before
  reuse. A partial job is preserved and stops the controller for inspection;
  it is never silently retrained or overwritten. Technical fixes must keep
  their provenance and the prescribed seed.
- Per-job artifact upload is acknowledged, then the bundle is downloaded and
  all listed checksums are verified before progressing. Completed EfficientNet
  restores are verified locally without redownloading their existing copies.
- A second launch is rejected while a controller owns the study. If it stops,
  inspect `status.json` and the indicated log first. Rerunning the launcher
  can reuse completed jobs under the same frozen specification; incomplete
  job or restore directories require explicit technical recovery.
- If Git becomes dirty during a long study, the controller waits before
  starting its next job. Commit legitimate changes; changing a pinned source
  requires a documented execution amendment rather than bypassing its guard.

The final aggregate includes native OOF, fold-0 screening, frozen-probe, and
head-diagnostic tables, error correlations, grouped conditional bootstrap
comparisons, and a Markdown report. Per-image outputs stay outside Git.
The report does not mix diagnostic single-fold scores with primary five-fold
scores or interpret fold variation as multi-seed robustness. Final publication
to the repository can be completed when the finished study is inspected.

## Pretrained provenance and implementation references

The public checkpoint manifest records exact byte hashes and immutable HF
revisions. HF files are downloaded with `hf-orie` into project-local storage.
The PyTorch/torchvision environment is preserved. Torchvision 0.14.1's legacy
EfficientNet filename carries an incorrect hash suffix; the full official
SHA-256 `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`
is pinned explicitly, matching both the existing cache and a fresh official
download. This upstream issue does not require changing the old weights.
[Upstream issue](https://github.com/pytorch/vision/issues/7744).

DINOv3 models use timm's native pooling and explicit local checkpoint loading.
ViT-S/16 retains timm 1.0.30's average patch-token pooling; rectangular 256×512
forward/backward is verified instead of silently switching to the model card's
square evaluation transform. All study images use the shared baseline
preprocessing. The default library transform is not applied in addition.
[timm model API](https://huggingface.co/docs/timm/en/reference/models),
[DINOv3 ViT model card](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m),
[DINOv3 ConvNeXt model card](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m).

The first preflight (`s3kat2kn`, retained locally under
`artifacts/backbone-preflight/attempt-1-fp16-overflow/`) found non-finite
ViT DINOv3 attention probabilities before any scientific run. The pinned
Torch 1.13.1 lacks SDPA, and timm's unfused FP16 QK product overflowed in the
first attention block. FP32 forward passed on the same real batch. The local
adapter therefore computes QK, softmax, and AV intermediates in FP32 while
retaining FP16 AMP for projections and the rest of training. Its state keys,
parameters, RNG, RoPE, pooling, masks, and dropout are preserved. This explicit
compatibility exception is recorded in resolved model configs and the GPU
preflight report for native and diagnostic ViT jobs. All other models and the
completed EfficientNet baseline retain their existing computation. Probes are
FP32 for all models. No shared library or dependency was replaced.

The implementation follows the numerical practice of the modern
[PyTorch SDPA math backend](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html),
whose intermediates remain float32 for half-precision input; it does not call
that newer API on this older runtime. CPU output/gradient parity and real-batch
CUDA forward/backward/restore checks cover the adapter.
