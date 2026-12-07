# Dental Age Estimation

This repository is the FKG UB × IIUM panoramic dental age research project.
Communicate with Orie primarily in Indonesian. Use `gh-orie`, `hf-orie`, and
`kaggle-orie` for their respective accounts; never print credentials.

- Read `docs/research-map.md`, `docs/data-contract.md`, and
  `docs/experiment-ledger.md` before changing experiments.
- New server comparisons follow `docs/comparison-protocol.md` and
  `configs/comparison-policy.yaml`. Orie authorized a harmonized protocol;
  notebook-specific recipes are historical references, not mandatory defaults.
  Freeze intended factor changes per family; preserve completed run records.
- Use only training seed `20260903` for initial experiments, including
  backbone fine-tuning, probes, screening, diagnostics, and CV. Multi-seed is
  deferred to a later, separately specified fine-tuning robustness phase with
  matched controls. Normal derived loader/worker/split seeds are preserved;
  do not launch additional training-seed replicas during exploration.
- Preserve `reference-notebook/` byte for byte. Commit only sanitized copies in
  `notebooks/archive/`; those have outputs and attachments removed.
- Keep radiographs, patient-level metadata/predictions, checkpoints, credentials,
  and W&B local files out of Git. Use the W&B destination in `configs/`: the
  user authorized migration to the new account's workspace after legacy access
  was denied. Do not upload radiographs to W&B.
- Use the project `.venv`; do not replace shared Python packages.
- Keep project work, datasets, run outputs, recovered artifacts, and project
  caches inside this repository. Run commands from its root. Configure W&B
  storage through `dental_age.tracking.configure_storage` before importing W&B.
- Record config, Git commit/dirty state, seed, environment, data hashes, split
  identity, metrics, and artifact checksums for every experiment.
- Preserve notebook-specific seeds/splits when claiming reproduction. A new
  split, dependency version, or evaluation policy is an explicit deviation.
- Notebook 06 already evaluated the historical holdout. Never describe it as a
  fresh unseen test set. Default training must only load development manifests.
- Keep changes small enough to review; commit and push meaningful milestones.
- Respect existing GPU processes. Start with small batches; do not run the
  entire historical experiment suite automatically.
