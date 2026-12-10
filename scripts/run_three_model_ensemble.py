"""Run the committed CPU-only three-model simplex study and restore its bundle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from dental_age.backbone_study import atomic_json
from dental_age.three_model_ensemble import METHODS, SCOPE, analyze, load_inputs, verify_spec
from dental_age.data import load_config
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run


def write_analysis(directory, analysis):
    analysis["predictions"].to_csv(directory / "oof_predictions.csv", index=False)
    analysis["curves"].to_csv(directory / "meta-training-curves.csv", index=False)
    write_json(directory / "metrics.json", analysis["metrics"])
    write_json(directory / "split-audit.json", analysis["splits"])
    for key, name in [("weights", "selected-weights.csv"), ("folds", "fold_metrics.csv"),
                      ("subgroups", "subgroup_metrics.csv"), ("bootstrap", "paired-bootstrap.csv")]:
        pd.DataFrame(analysis[key]).to_csv(directory / name, index=False)
    for key in ["base_residual_correlation", "base_absolute_error_correlation"]:
        analysis[key].to_csv(directory / f"{key}.csv", index_label="method")
    lines = ["# Stage 08A three-model simplex ensemble", "",
             "1,727 development images; five frozen folds; base training seed 20260903; CPU only.",
             "231 nonnegative weight triples summing to one, step 0.05; MAE fit on the other four folds.",
             "Matched two-model control restricts EfficientNet weight to zero, using the same 0.05 grid.",
             "Prior two-model 0.01 MAE/composite outputs are reused without refitting.", "",
             "| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE | Composite |",
             "| :-- | --: | --: | --: | --: | --: |"]
    for name, row in analysis["metrics"].items():
        lines.append(f"| {name} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['macro_mae']:.4f} | {row['tail_45plus_macro_mae']:.4f} | {row['composite']:.4f} |")
    lines += ["", "## Predeclared MAE comparisons", ""]
    for row in analysis["bootstrap"]:
        lines.append(f"- {row['candidate']} − {row['reference']} ({row['role']}): {row['mae_difference']:+.4f}, conditional 95% CI [{row['conditional_ci95_low']:+.4f}, {row['conditional_ci95_high']:+.4f}].")
    lines += ["", "All methods retained; no full-OOF refit or score-selected deployment winner.",
              "Bootstrap conditions on fitted predictions; no refitting, multiplicity correction or training-seed robustness.",
              "EfficientNet uses the earlier native-head/common-LR recipe; ConvNeXt uses standardized head/target and low backbone LR.",
              "This tests combined prediction pipelines; it does not isolate backbone/pretraining causality.",
              "Cross-fitting excludes direct held labels from meta-fit, but base OOF dependencies and checkpoint selection remain.",
              "This is not fully nested or independent test evaluation. Historical holdout remains excluded.", ""]
    (directory / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08a-three-model.yaml")
    parser.add_argument("--validate-inputs", action="store_true", help="Read-only input verification; no new weight fitting")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise SystemExit("Run from this project's root")
    spec, parent, fixed = verify_spec(args.spec)
    if args.validate_inputs:
        manifest, _, _, records = load_inputs(spec, parent, fixed)
        print(json.dumps({"development_images": len(manifest), "validated_inputs": records}, indent=2))
        return
    if git_state()["dirty"]:
        raise SystemExit("Commit source and frozen protocol before fitting")
    directory = Path(spec["output"])
    directory.mkdir(parents=True, exist_ok=False)
    status = {"name": spec["name"], "scope": SCOPE, "status": "starting", "started_at": utc_now(),
              "new_training_jobs": 0, "gpu_training": False}

    def update():
        status["updated_at"] = utc_now()
        atomic_json(directory / "status.json", status)

    update()
    try:
        config = {**spec, "scope": SCOPE, "tracking": {**load_config("configs/baseline.yaml")["tracking"], "group": spec["name"]}}
        write_json(directory / "config.json", config)
        write_json(directory / "provenance.json", {"created_at": utc_now(), "git": git_state(), "environment": environment(),
                   "source_sha256": spec["source_sha256"], "spec_sha256": file_hash(args.spec),
                   "manifest_sha256": spec["manifest_sha256"], "scope": SCOPE, "new_training_jobs": 0})
        with start_run(config, directory, "three-model-ensemble", spec["name"]) as run:
            write_json(directory / "wandb-run.json", {"id": run.id, "url": run.url})
            status.update(status="validating-inputs", run_id=run.id, wandb_url=run.url)
            update()
            manifest, predictions, controls, inputs = load_inputs(spec, parent, fixed)
            write_json(directory / "input-results.json", inputs)
            for record in inputs.values():
                run.use_artifact(record["artifact"], type="cross-validation")
            status["status"] = "cross-fitting"
            update()
            analysis = analyze(manifest, predictions, controls, spec["seed"], spec["bootstrap_draws"])
            write_analysis(directory, analysis)
            for name, metrics in analysis["metrics"].items():
                run.summary.update({f"{name}/{key}": value for key, value in metrics.items() if value is not None})
            for row in analysis["weights"]:
                for name in ("weight_dinov3", "weight_imagenet", "weight_efficientnet"):
                    run.summary[f"selected_weights/{row['method']}/fold_{int(row['held_fold'])}/{name}"] = row[name]
            run.summary.update({"holdout_evaluated": False, "new_training_jobs": 0, "meta_rule_fits": 10,
                                "primary_mae_difference": analysis["bootstrap"][0]["mae_difference"]})
            names = ["config.json", "provenance.json", "input-results.json", "oof_predictions.csv", "metrics.json",
                     "split-audit.json", "meta-training-curves.csv", "selected-weights.csv", "fold_metrics.csv",
                     "subgroup_metrics.csv", "paired-bootstrap.csv", "base_residual_correlation.csv",
                     "base_absolute_error_correlation.csv", "report.md"]
            write_json(directory / "checksums.json", {name: file_hash(directory / name) for name in names})
            artifact = log_files(run, spec["name"], "cross-validation", [directory / name for name in names + ["checksums.json"]],
                                 metadata={"scope": SCOPE, "methods": METHODS, "base_training_seed": spec["seed"], "meta_rule_fits": 10})
            artifact.wait()
            result = {"status": "complete", "scope": SCOPE, "run_id": run.id, "wandb_url": run.url,
                      "artifact": artifact.qualified_name, "holdout_evaluated": False, "new_training_jobs": 0,
                      "metrics": analysis["metrics"], "primary_comparison": analysis["bootstrap"][0]}
        write_json(directory / "upload.json", result)
        status["status"] = "verifying-cloud-restore"
        update()
        with (directory / "cloud-restore.log").open("a") as output:
            subprocess.run([sys.executable, "scripts/restore_run.py", result["run_id"]], stdout=output, stderr=subprocess.STDOUT, check=True)
        restore = json.loads((Path("artifacts/restored") / result["run_id"] / "RESTORE_VERIFICATION.json").read_text())
        if not restore["all_sha256_match"] or restore["artifact"] != result["artifact"]:
            raise ValueError("Cross-fitting cloud restore failed")
        write_json(directory / "result.json", result)
        status.update(status="complete", completed_at=utc_now(), restore_verified_files=restore["verified_files"], result=result)
        update()
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as error:
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        update()
        raise


if __name__ == "__main__":
    main()
