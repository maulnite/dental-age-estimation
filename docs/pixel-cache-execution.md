# Deterministic preprocessing cache

The baseline's fixed input recipe converts each original radiograph to RGB,
resizes it to 512 × 256, then applies training augmentation and normalization.
Only the RGB conversion and resize are deterministic. Their exact uint8 output
can be cached without changing the model's inputs.

On 2026-12-07, a 24-image CPU profile measured 6.416 seconds for raw decode and
resize versus 0.107 seconds for reading already-resized pixels. This is a small
preprocessing microbenchmark, not an end-to-end training speed claim. Shared
host load also affects epoch duration. The local measurements are retained in
`runs/baseline-efficientnet-fivefold-v1/preprocessing-profile.json`.

## Equivalence and integrity

`scripts/build_pixel_cache.py` uses the existing pipeline's first `Resize`
transform on the original RGB images. It stores a uint8 memory-mapped array
and local sample index under `data/cache/`, then verifies every stored row
against the SHA-256 of the canonical resized pixels computed directly from
the originals. It records the frozen development-manifest hash, file hashes,
geometry, library versions, code revision, and verified-image count.

The loader checks the pinned audit, cache/index file hashes, sample membership,
shape, dtype, and Pillow/torchvision versions. Training augmentation still runs
after retrieving the cached RGB image. The existing first resize is retained;
at the target dimensions it preserves the cached pixels.

Tests compare complete image and age tensors, sample order, and shuffled
two-worker batches for epochs 1, 7, and 20 between raw and cached loading.
They include grayscale, RGB, and RGBA source files, validation transforms, and
rejection of modified caches, missing samples, and mismatched geometry.

Cached radiographs and their sample index stay on this server. W&B receives
only the aggregate cache audit and its hashes; no cached pixels are uploaded.

## Five-fold baseline execution amendment

The scientific baseline configuration, split, seed, optimizer, augmentation,
checkpoint-selection rule, and epoch budget remain frozen. Folds 0–2 use the
original raw-image loading path. Cached loading is restricted to folds 3–4
and requires an explicit execution specification after the full cache audit
passes. The trainer's source revision differs for that optional loading path;
both original and cached implementations are recorded explicitly.

The original `configs/baseline-cv.yaml` and its local `protocol.json` snapshot
are preserved. The execution amendment separately pins the new trainer and
cache-loader source hashes and the verified audit SHA-256. Per-fold configs,
provenance, the OOF bundle, and W&B record which path was used. The controller
requires `--execution-plan` to accept this source change; it cannot silently
continue under the original source-only guard.

```bash
.venv/bin/python scripts/build_pixel_cache.py
.venv/bin/python scripts/verify_pixel_cache.py
```

The cache must pass its complete pixel audit before generating and freezing
the execution specification or starting either cached fold.

The audit passed for **1,727/1,727** development images in 79.83 seconds and is
backed up in [W&B run x0n1t5f6](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/x0n1t5f6).
All **120 real-data tensor pairs** from 40 images at epochs 1/7/20 also matched
bitwise, with matching labels and order. The local audit and proof are in
`data/cache/baseline-rgb-256x512-v1/`; the
[frozen execution specification](../configs/baseline-cv-cache-execution.yaml)
pins their exact SHA-256 values and source implementations.

To repeat the real-data tensor check after the frozen proof exists, pass
`--output artifacts/verification/cache-input-recheck.json`. The verifier
refuses to overwrite the original proof.

[Source consistency verification](baseline-source-verification.json) confirms
that the model factory, augmentation, seed/worker functions, prediction,
checkpoint save helper, and training epoch loop are unchanged from fold 0.
The metric module is byte-identical and all five runs recorded the same
relevant package versions. The source changes are confined to optional input
loading and tracking/provenance integration.
