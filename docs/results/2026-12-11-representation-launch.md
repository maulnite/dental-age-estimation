# Stage 08C representation screening — launch record

The four-variant screening queue launched **2026-12-11 at 08:46:33 UTC**
from clean Git **`5b9bac7`**. This page records launch verification; final
scientific scores are pending. See the [frozen protocol](../representation-screen-protocol.md)
and [machine-readable specification](../../configs/representation-screen.yaml).

## Scope and controls

| Variant | Input | Execution |
| :-- | :-- | :-- |
| stretch_256 | Direct resize 256 × 512 | Reuse verified run `9b44322d` |
| letterbox_256 | Preserve aspect, black padding, 256 × 512 | First new job, [555249d6](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/555249d6) |
| letterbox_320 | Preserve aspect, black padding, 320 × 640 | Queued after first job and cloud verification |
| dualview_320 | Global + geometric dental crop, each 320 × 640 | Queued; shared backbone and concatenated global/local/difference head |

All use **seed 20260903**, frozen development **fold 0**, **1,382 train /
345 validation** images, physical batch **16**, backbone/head LR **3e-5/2e-4**,
20-epoch maximum and patience 5. Other training controls are unchanged from
the stable low-LR family; dual-view uses synchronized augmentation draws.
The historical holdout stays excluded. Single-fold screening scores are
separate from the earlier pooled five-fold OOF results.

The primary comparison is dualview-320 minus letterbox-320 validation MAE.
The three-dimensional fusion head is part of the declared intervention.
All outcomes are retained; no winner promotion, later-stage training or
additional seeds start automatically.

## Technical verification before launch

- **163 tests passed**; new and frozen low-LR epoch computations are AST-identical.
- **120 real augmented stretch/control pairs** match bitwise; **12 dual/global
  view and subsequent RNG pairs** match bitwise.
- Original stretch model state and CPU RNG match at initialization.
- Sixteen training examples from both institutions were reviewed privately;
  the geometric crop supports screening, without claiming clinical segmentation.
- Every variant passed physical batches **2 → 8 → 16**, four successful updates,
  finite parameters, changes in both optimizer groups and exact checkpoint replay.
- All **10 restored control payloads** were rehashed. The
  [preflight run hvhmqxd4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/hvhmqxd4)
  finished; both numeric payloads were downloaded with matching SHA-256 values.

| Variant | Batch-16 peak allocated GPU memory |
| :-- | --: |
| stretch_256 | 2.83 GiB |
| letterbox_256 | 2.83 GiB |
| letterbox_320 | 4.22 GiB |
| dualview_320 | 7.98 GiB |

The preflight used training images only, with no validation ranking. Its
weights are technical checks, not candidate models. Aggregate evidence is
pinned in the specification. Contact sheets and radiographs remain private
on the server and were not uploaded to Git or W&B.

## Background execution

Controller PID/session **3839**, parent PID **1**, with launch Git `5b9bac7`;
the first worker is PID **4054**. Process start ticks are recorded locally to
distinguish later PID reuse. Scientific outputs stay under
`runs/representation-screen-v1/`; controller log is
`artifacts/representation-screen-controller.log`.

```bash
.venv/bin/python scripts/status_representation_screen.py
```

The controller checks clean source/evidence at job boundaries, retains
best/last checkpoints, backs up each improvement, downloads and verifies
completed bundles, then writes a fold-0 numeric comparison and restores it.
Inspect the existing state on later requests; do not launch a duplicate queue.

## First healthy epoch and cloud checkpoint

The first letterbox-256 epoch completed with **83 successful optimizer
updates**, four AMP skips, finite loss **0.13057**, prediction standard
deviation **13.096 years** and **332 unique predictions** across all 345
validation rows. The measured train/validation epoch took **40.0 seconds**,
excluding checkpoint upload. These are startup checks, not a final score.

At **08:48:34 UTC**, an independent W&B API read confirmed run `555249d6`
was running and artifact **`server-checkpoint-555249d6:v0`** was
**COMMITTED**, containing `best.pt` with epoch-1 metadata. The worker printed
the epoch record only after its checkpoint upload acknowledgment. Local
launch/checkpoint evidence remains under ignored `artifacts/`.

The controller and first worker remained alive in session 3839 after these
checks. The queue is left running; later monitoring reads its existing state.
