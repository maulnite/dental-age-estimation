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
| 2026-12-07 | split-freeze | Reconstructed | Development manifest SHA-256 `375169d0dfd5dee6589bfcdf18cd5d40aca0ea96cff35ca395bc03b7c1d65e43`; original saved 07B membership map not recovered |
| 2026-12-07 | research-login | Verified | Project-local credential authenticates as `orieabyanm`; no key stored in Git and shared `~/.netrc` unchanged |
| 2026-12-07 | legacy-wandb-access | Denied | Reading legacy runs and online run initialization return 403. Offline audit sync CLI reported done, but remote run/artifact existence could not be verified; cloud sync not considered confirmed |
| 2026-12-07 | wandb-migration | User-authorized | Keep project name `orie-dental-age-estimation`; use new account's default entity `orieabyanm-brawijaya-university`; historical entity remains documented |
| 2026-12-07 | online-audit | Finished | [Run d82zs0m2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/d82zs0m2); clean Git `dae8a2f`; canonical `data/processed/legacy-v2/`; provenance artifact `server-cleanv3-provenance:v0` restored with matching SHA-256 |
| 2026-12-07 | online-gpu-smoke | Finished, not a scientific score | [Run fefabfd2](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/fefabfd2); clean Git `dae8a2f`; 2 optimizer updates, 0 AMP skips; checkpoint restore SHA-256 `03687acec5ea7ad6106e008b559f04bcc5cfdb5b55d8b698aad0f3af8eb6b5e3` |
| 2026-12-07 | baseline-fold0 | Running | [Run e94464b8](https://wandb.ai/orieabyanm-brawijaya-university/orie-dental-age-estimation/runs/e94464b8); clean Git `533fd10`; EfficientNet-B0, 1,382 train / 345 validation; 20 epochs maximum, patience 5; validation only |
| 2026-12-07 | ci-template | Prepared, inactive | GitHub OAuth token lacks `workflow` scope; retained workflow template in `ci/` and local test execution; no permission changes |
