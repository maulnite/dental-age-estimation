# Server operating guide

Run commands from the repository root. Use `.venv/bin/python`, not an
unqualified `python`: the shell's active `orie` environment does not contain its
own Python executable on this server, so it resolves to `/opt/conda/bin/python`.

The project venv reuses the existing PyTorch CUDA 11.6 installation through
`--system-site-packages`. Additional tools were installed only inside `.venv`;
shared packages were not changed. This is a server-compatible bootstrap, not
a portable container image. `requirements/server.txt` captures the relevant
tested versions for a later clean environment.

On this server, the bootstrap used the existing CUDA stack:

```bash
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install pip==25.3
.venv/bin/python -m pip install wandb==0.23.1 pytest==8.4.2
.venv/bin/python -m pip install -e . --no-deps
```

For a fresh Linux/Python 3.10 environment with no shared packages to reuse:

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements/server.txt
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m dental_age.cli doctor
```

The CUDA wheels require a compatible NVIDIA driver. Compare `doctor` output
with the recorded environment before interpreting numerical differences.

## Workspace storage

Keep all project work under the repository root. Existing code, notebook
references, datasets, manifests, run outputs, and recovered checkpoints are
stored here. The GitHub remote remains `maulnite/dental-age-estimation`.

| Local directory | Contents |
| :-- | :-- |
| `runs/` | Training/audit/recovery run records, checkpoints, predictions, W&B logs |
| `artifacts/recovered-kaggle/` | Original recovered Kaggle outputs and weights |
| `artifacts/restored/` | Verified copies downloaded from W&B |
| `artifacts/torch-cache/` | Pretrained model downloads |
| `artifacts/wandb-cache/` | W&B cache and core service logs |
| `artifacts/wandb-staging/` | W&B artifact upload staging |
| `artifacts/wandb-downloads/` | Default W&B artifact downloads |
| `artifacts/wandb-config/` | Project-local W&B SDK settings |
| `data/` | Source archive, extracted data, frozen manifests, source provenance |

The tracking, login, restore, and sync helpers configure W&B storage before
importing its SDK. For a new script using the W&B API directly, call
`dental_age.tracking.configure_storage()` from the repository root first.
Run-specific logs still use the directory passed to `start_run`.
These locations follow the [official W&B directory settings](https://docs.wandb.ai/models/track/environment-variables).

On 2026-12-07, eight existing W&B core-log symlinks pointing outside the project
were replaced with verified local file copies. Source logs in the shared cache
were preserved. The local verification record is
`artifacts/workspace-storage/verification.json`; historical experiment files
and their recorded checksums were preserved.

## Credentials

```bash
hf-orie auth whoami
.venv/bin/python scripts/login_wandb.py
```

The W&B helper prompts with hidden input and validates the account through the
API. It creates `.secrets/wandb-api-key` with mode 0600; `.secrets/` is ignored
by Git. It does not update `~/.netrc` or replace the shared server's W&B account.
Never paste keys into commits, YAML, or chat. Training defaults to the project
credential; an explicitly supplied `WANDB_API_KEY` can also be used.

The active entity is `orieabyanm-brawijaya-university`, project
`orie-dental-age-estimation`. Orie authorized this new destination after the
historical `rizalespeub-brawijaya-university` workspace returned 403. Keep this
migration distinct from recovery of historical W&B artifacts, which remains
unverified.

Hugging Face uses the `hf-orie` profile. On intake, the supplied dataset URL
returned 404 with the current fine-grained token. A 404 cannot distinguish
missing repositories from insufficient private-repo permissions. Verify the
token's read permission for the dataset in the HF web account, then retry:

```bash
.venv/bin/python scripts/fetch_hf.py
```

The fetch helper resolves `main` to a commit SHA and downloads through
`hf-orie --revision <sha>`. It only records a successful download. To use the
HF source, set `data_root: data/raw/hf` and
`source_record: data/raw/hf/source.json` in a new data config; prepare into a
new output directory. Do not overwrite frozen manifests. Confirm metadata and
ordered image digests match before calling it equivalent to the Kaggle source.

## Dataset fallback used for initial validation

```bash
kaggle-orie datasets download orieabyanmaulana/dental-riset -p data/downloads -q
.venv/bin/python scripts/extract_kaggle.py
```

The extraction helper retains only the combined images/metadata and records
the downloaded ZIP's SHA-256. The CLI downloads the currently available Kaggle
version; the ZIP hash identifies the exact retrieved bytes. Keep that archive
until an independently retrievable, pinned source is confirmed.

## Data preparation

```bash
.venv/bin/python -m dental_age.cli prepare \
  --config configs/data.yaml \
  --output data/processed/legacy-v2
```

Preparation hashes and decodes every raw image, validates the notebook data
contract, reconstructs the two historical split protocols, and saves a
development-only training manifest. It refuses to overwrite an existing output
directory. A mismatch stops the command; inspect the source and dependency
versions instead of changing expected counts to make it pass.

W&B starts before data preparation. When deliberately working without an
authenticated research account, `--tracking-mode offline` creates an explicit
local W&B run. It does not claim cloud tracking or use the shared account.
After login, sync it with the project-aware helper:

```bash
.venv/bin/python scripts/sync_wandb.py \
  runs/data-audit/wandb/offline-run-<timestamp>-<id>
```

The helper reads the destination from `configs/baseline.yaml` and verifies the
remote run after the CLI returns. Use `--include-synced` explicitly when moving
a previously marked run to the newly authorized workspace.

The two initial attempts to migrate legacy-entity offline runs reported CLI
success but failed remote verification. They are not considered synced. The
canonical audit and successful GPU smoke were instead executed online in the
new workspace. Verify any future offline sync through the API; do not infer
success from the CLI message alone.

## First training milestone

```bash
# Bounded GPU validation: 2 train + 2 validation batches, one epoch.
.venv/bin/python -m dental_age.cli train --smoke

# Scientific development baseline: up to 20 epochs, patience 5.
.venv/bin/python -m dental_age.cli train --config configs/baseline.yaml --fold 0
```

The verified training implementation currently covers the Notebook 01
torchvision model recipe on the **07B development split**, with a clear
deviation recorded in the config. It does not yet implement the complete
historical ablation/dual-view/stacking suite. Those notebooks remain reference
code; follow the staged reproduction order in `research-map.md`.

The baseline loads only `development.csv`, verifies its frozen digest and
current image hashes, and rejects holdout rows or group leakage. Models select
by validation MAE. A single-fold command records an early-stopping validation
estimate. The five-fold controller below combines all five runs into a
complete development OOF result; neither is an untouched test score.

On this shared A100, the default allocator cap is 20% of device memory and the
CPU thread cap is 4. Other GPU processes are preserved. A smoke run uses batch
size 2; normal baseline batch size is 16. Configuration changes need a new run.

Each unique run directory holds config, environment/Git provenance, history,
dummy baseline, best/last full-state checkpoints, validation predictions,
subgroup metrics, checksums, and a completion record. Best checkpoints are
logged to W&B as improvements occur; the final versioned bundle backs up best
and last checkpoints plus numeric predictions. No radiographs are uploaded.
The saved optimizer/scaler/RNG states support future recovery tooling; the CLI
does **not yet expose automatic training resumption**.

Smoke runs are marked `scope=smoke-only` in all provenance and W&B records.
Their metrics are pipeline checks, not scientific results.

## Five-fold baseline confirmation

The study completed on 2026-12-07: pooled OOF MAE **3.0336 years** on 1,727
images. All five model bundles and the OOF bundle were restored and verified.
See the [full report](results/2026-12-07-baseline-fivefold.md).

The [frozen protocol](baseline-cv-protocol.md) reuses the completed fold 0 and
extends the same baseline to folds 1–4. Its controller runs one training process
at a time, verifies completed folds, and publishes a complete development OOF
bundle with lineage to each model artifact:

```bash
# Execution used after fold 2 completed: reuse the verified raw runs
# and enable the audited, input-equivalent cache only for folds 3 and 4.
# This study is complete; inspect its status before launching any training.
.venv/bin/python -u scripts/run_baseline_cv.py \
  --execution-plan configs/baseline-cv-cache-execution.yaml \
  --reuse 1=runs/20261207T090810Z-baseline-efficientnet-development-f1-55ce3a6d \
  --reuse 2=runs/20261207T101333Z-baseline-efficientnet-development-f2-cf5af2f4
# Lightweight progress view; safe to run during training.
.venv/bin/python scripts/status_baseline_cv.py
```

Local progress and logs are in `runs/baseline-efficientnet-fivefold-v1/`:
`status.json`, `logs/foldN.log`, and the final `aggregate/` directory.
The initial fold 1 was launched immediately after freezing the protocol;
the controller waits for its completion marker and validates its outputs.
A file lock prevents a second controller. Existing fold directories are
never retrained automatically; a restarted controller accepts reviewed,
completed runs through `--reuse FOLD=DIRECTORY`.

Aggregation requires exactly one prediction for every frozen development ID,
correct labels and fold membership, matching configuration/source/manifest,
and verified checkpoint/prediction checksums. It rejects smoke runs, partial
OOF coverage, duplicates, relabelled samples, and groups spanning folds.
New training starts only from a clean Git state. The original scientific
configuration and metric implementation remain pinned. The explicit
[cache execution amendment](pixel-cache-execution.md) permits the additional
input-equivalent loading path for folds 3–4; original folds 0–2 keep their
original trainer source digest. Both implementations and the equivalence
evidence are recorded in the final OOF artifact.

The separate OOF summary run can be recovered with `scripts/restore_run.py`
just like the per-fold model runs. OOF numerical outputs stay outside Git;
aggregate metrics, figures, and reports are committed.

## Recover artifacts

```bash
.venv/bin/python scripts/restore_run.py <wandb-run-id>
```

This downloads the final versioned model, smoke, or cross-validation bundle into a new
`artifacts/restored/<id>/` directory, verifies every listed SHA-256, and writes
`RESTORE_VERIFICATION.json`. It refuses to overwrite an existing restore.
Model bundles contain config/provenance, history, numeric predictions, and
best/last full-state checkpoints. OOF bundles contain numerical predictions,
aggregate metrics, input-run lineage, protocol, and execution evidence. Neither
contains radiographs. A restore test
on the online smoke checkpoint confirmed that the downloaded bytes match the
saved manifest. See the ledger for the run and artifact reference.

The same helper supports the recovered historical model bundle. For original
Kaggle downloads, exact split confirmation, and versioned backup procedures,
see [historical recovery](legacy-recovery.md).

### Seeded W&B artifact compatibility

The pinned W&B 0.23.1 SDK generates artifact client IDs from Python's global
RNG. Repeating a training seed across processes can reuse a client ID for a
different artifact digest and trigger `Invalid Client ID digest`. This is
[upstream issue 11064](https://github.com/wandb/wandb/issues/11064), fixed by
[PR 11039](https://github.com/wandb/wandb/pull/11039).

`tracking.isolate_artifact_ids()` applies that fix only for SDK 0.23.1: a
dedicated RNG supplies IDs, both imported function references are replaced,
and child processes reseed the private RNG after fork. Installed packages are
unchanged. Tests verify ID independence across repeated seeds and that ID
generation does not consume the training RNG. Scientific training uses two
data-loader workers with explicit per-epoch Torch generators and worker seeds;
its trainer, metric implementation, hyperparameters, and data stay pinned.
Online best-checkpoint uploads now wait for acknowledgement, so upload errors
surface immediately.

Fold 1 completed all 20 epochs before this upload failure surfaced. Its nine
original artifact files and checksums remain intact. To finish packaging such
a completed run without retraining:

```bash
.venv/bin/python scripts/recover_run_artifact.py runs/<completed-training-directory>
```

The helper verifies local checksums, checkpoints, stopping criteria, metrics,
and run identity before resuming that existing W&B run solely to upload its
bundle. It records separate recovery provenance and creates the completion
record only after upload succeeds. Normal new runs retain `resume=never`.

The aggregate README figure can be regenerated with the existing server
Matplotlib 3.6.3 installation:

```bash
.venv/bin/python scripts/plot_cohort.py
```

For a completed scientific development run, generate its aggregate training
curves with:

```bash
.venv/bin/python scripts/plot_training.py runs/<completed-run-directory>
```

## Validation and commits

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q src scripts
git status --short
git add <source-config-doc-files>
git commit -m '<meaningful milestone>'
git -c 'credential.helper=!gh-orie auth git-credential' push
```

Commit scientific code before expensive training. Record the run URL, Git SHA,
config, split digest, metrics, and deviations in `experiment-ledger.md` after
each milestone. Avoid storing individual images/ages/predictions in Git.

The GitHub Actions definition is supplied as a template in `ci/`; it is not
active because the current GitHub OAuth token lacks the `workflow` scope.
Local checks do not depend on that permission.

## Stage 08C detached screening

This queue completed on 2026-12-11. See the
[verified final report](results/2026-12-11-representation-screen.md); retain
the following commands for inspection and recovery, without relaunching it.

The [frozen representation protocol](representation-screen-protocol.md) starts
one reused control plus three sequential fold-0 jobs. Launch evidence is in the
[2026-12-11 record](results/2026-12-11-representation-launch.md). Inspect the
existing process rather than starting another controller:

```bash
.venv/bin/python scripts/status_representation_screen.py
tail -n 20 artifacts/representation-screen-controller.log
tail -n 20 runs/representation-screen-v1/logs/letterbox_256.log
```

Use the active variant from the status command for the last log path. The
launch PID/session identity is recorded under ignored
`artifacts/representation-screen-launch.json`; live queue state is
`runs/representation-screen-v1/status.json`. The controller runs in an
independent Linux session, records durable logs, verifies each completed
model's cloud restore and stops on failure. It refuses to overwrite an
existing queue; preserve and inspect partial outputs before any recovery.
Commit documentation edits promptly: new jobs wait for a clean Git tree.
After all three jobs finish, the controller uploads and restores the numeric
fold-0 summary. Five-fold promotion and later stages are separate decisions.

## Stage 08D CPU expert gating

The [frozen gating protocol](stage08d-gating-protocol.md) uses saved 08C
predictions only. Inspect the existing run; scientific image training and
08E are not started by this script:

```bash
cat runs/stage08d-expert-gating-v1/status.json
tail -n 20 artifacts/stage08d-gating-controller.log
.venv/bin/python scripts/run_expert_gating.py --validate-inputs
```

The output directory is created once and will not be overwritten. Its
numeric bundle includes all 20 JSON rules, selected parameters and complete
search curves. Cloud rules and original parent bundles are independently
verified by `scripts/verify_expert_gating.py`; use a new `--output` path for
an additional verification rather than replacing an existing proof. Numeric
sample predictions stay in ignored `runs/` and private W&B; Git receives only
aggregate reports, figures and verification summaries.

## Stage 08E detached five-fold continuation

The [08E queue](results/2026-12-11-representation-fivefold.md) completed and
independently verified on 2026-12-11 at 15:38:04 UTC. Eight new jobs and two
reused fold-0 models cover all development folds. Inspect this existing queue:

```bash
.venv/bin/python scripts/status_representation_cv.py
tail -n 20 runs/stage08e-representation-fivefold-v1/controller.log
tail -n 20 runs/stage08e-representation-fivefold-v1/logs/letterbox_320-f1.log
```

Use the active job from status for its log filename. `launch.json` records the
detached controller PID/start ticks; `status.json` records progress and errors.
The queue waits for a clean Git tree and at least 12 GiB free GPU memory
before each new child. It stops on failure without overwriting partial runs.
After all folds it publishes/restores two OOF bundles and a fixed-fusion
summary, then runs independent verification to `verification.json` before
declaring completion. Inspect status when asked; do not keep an interactive
session waiting through training. No later experiment starts automatically.

## Stage 08F CPU fusion

The [08F study](results/2026-12-11-stage08f-fusion.md) completed and verified
on 2026-12-11 at 18:06:00 UTC: four methods, 20 meta-rule fits, CPU only.
Keep the [frozen protocol](stage08f-fusion-protocol.md) and inspect the existing
run; input validation below is read-only:

```bash
.venv/bin/python scripts/run_dual_fusion.py --validate-inputs
.venv/bin/python scripts/status_dual_fusion.py
tail -n 20 artifacts/stage08f-controller.log
```

The launch receipt is `artifacts/stage08f-launch.json`; scientific output and
status live in `runs/stage08f-dual-fusion-v1/`. The runner publishes/restores
the numeric bundle, independently refits/replays all rules, then marks complete.
It stops on failure without overwriting outputs. No full-OOF refit, extra
training seed, image model or specialist starts automatically.

## Documentation references

- [W&B initialization](https://docs.wandb.ai/models/ref/python/functions/init)
- [W&B artifact versioning](https://docs.wandb.ai/models/artifacts)
- [HF download and revision pinning](https://huggingface.co/docs/huggingface_hub/v0.36.0/en/guides/download)
