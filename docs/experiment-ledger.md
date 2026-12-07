# Experiment ledger

Append one record per meaningful server experiment. Distinguish recovered
Kaggle outputs from server measurements. W&B run links, Git commits, artifact
paths/digests, and deviations belong here; patient-level data do not.

| Date (UTC) | ID | Status | Evidence / decision |
| :-- | :-- | :-- | :-- |
| 2026-12-07 | intake | Complete | 21 executed source notebooks; checkpoint/CSV files absent at intake; historical result anchors in research map |
| 2026-12-07 | github | Complete | Private repository `maulnite/dental-age-estimation`; preserve originals locally, archive output-free references |
| 2026-12-07 | hf-discovery | Access unresolved | Supplied repo `dental-research-filkom/fkg-ub-iium-panoramic-full` returns 404 through authenticated API and `hf-orie download`; token is fine-grained; no credential permissions changed |
| 2026-12-07 | source-download | Complete | Original notebook Kaggle source downloaded; ZIP SHA-256 `18aec35197adf416407dc40e4558efb95ce3fa3a3998af6b716bf2ec29503e41`; HF revision equivalence not verified |
| 2026-12-07 | data-reconstruction | Complete locally | 2,123/2,123 images hashed and decoded; V2=2,024; V3=2,015; development=1,727; historical holdout=288; group/hash leakage=0 |
| 2026-12-07 | split-freeze | Confirmed after recovery | Development manifest SHA-256 `375169d0dfd5dee6589bfcdf18cd5d40aca0ea96cff35ca395bc03b7c1d65e43`; recovered 07B/08E maps match all 1,727 IDs, sources, ages, groups, and CV folds |
| 2026-12-07 | research-login | Verified | Project-local credential authenticates as `orieabyanm`; no key stored in Git and shared `~/.netrc` unchanged |
| 2026-12-07 | legacy-wandb-access | Denied | Reading legacy runs and online run initialization return 403. Offline audit sync CLI reported done, but remote run/artifact existence could not be verified; cloud sync not considered confirmed |
| 2026-12-07 | wandb-migration | User-authorized | Keep project name `orie-dental-age-estimation`; use new account's default entity `orieabyanm-brawijaya-university`; historical entity remains documented |
| 2026-12-07 | online-audit | Finished | [Run d82zs0m2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/d82zs0m2); clean Git `dae8a2f`; canonical `data/processed/legacy-v2/`; provenance artifact `server-cleanv3-provenance:v0` restored with matching SHA-256 |
| 2026-12-07 | online-gpu-smoke | Finished, not a scientific score | [Run fefabfd2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/fefabfd2); clean Git `dae8a2f`; 2 optimizer updates, 0 AMP skips; checkpoint restore SHA-256 `03687acec5ea7ad6106e008b559f04bcc5cfdb5b55d8b698aad0f3af8eb6b5e3` |
| 2026-12-07 | baseline-fold0 | Finished | [Run e94464b8](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e94464b8); clean Git `533fd10`; EfficientNet-B0, 1,382 train / 345 validation; best epoch 20/20; MAE 2.7152, RMSE 3.9234, R² 0.9174; holdout excluded; [full report](results/2026-12-07-baseline-fold0.md) |
| 2026-12-07 | baseline-restore | Verified | Final model bundle downloaded from W&B; all 9 listed SHA-256 values match, including best/last checkpoints and predictions |
| 2026-12-07 | historical-recovery | Finished | [Run 6nxd8ca4](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/6nxd8ca4); clean Git `9851b01`; 07B/08E OOF + 15 checkpoint files from 08G.1 backed up with sources; 17 core digests match remote manifest; final historical checkpoint restored and verified; [recovery report](legacy-recovery.md) |
| 2026-12-07 | ci-template | Prepared, inactive | GitHub OAuth token lacks `workflow` scope; retained workflow template in `ci/` and local test execution; no permission changes |
| 2026-12-07 | workspace-storage | Verified | All existing project work and outputs are local to this repository; eight external W&B core-log links replaced with checksum-verified file copies; 159 existing artifact entries verified against their manifests; W&B cache/staging/config/download paths now project-local; offline SDK storage check passed; 16 tests passed; local evidence in `artifacts/workspace-storage/verification.json` |
| 2026-12-07 | baseline-fivefold-plan | Frozen | Reuse fold 0 `e94464b8`; train folds 1–4 sequentially with unchanged baseline configuration, seed, trainer, metrics, and manifest; [protocol](baseline-cv-protocol.md); primary metric pooled development OOF MAE |
| 2026-12-07 | baseline-fold1 | Finished and restored | [Run 55ce3a6d](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/55ce3a6d); clean training Git `a009767`; 1,379 train / 348 validation; selected epoch 16/20; MAE 2.9356, RMSE 4.0815, R² 0.9268; all 9 restored artifact checksums matched |
| 2026-12-07 | baseline-fold1-upload | Recovered, no retraining | W&B 0.23.1 reused seeded artifact client IDs and rejected uploads after training; original local files preserved; project tracking backports upstream PR 11039 without changing installed packages or the frozen trainer; recovery Git `15eebf9`; original run resumed solely for bundle upload |
| 2026-12-07 | tracking-seed-compat | Verified online | [Run 69bhua9c](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/69bhua9c); two checkpoint artifacts uploaded successfully with seed 20260903 reset before each; diagnostic only, no training/patient data; 30 tests passed |
