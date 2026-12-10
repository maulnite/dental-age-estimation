"""Run the committed CPU-only fixed-ensemble study, then cloud-restore its bundle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Process-local: this stage never fits an image model.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from dental_age.backbone_study import atomic_json
from dental_age.data import load_config
from dental_age.fixed_ensemble import BLEND, MODELS, SCOPE, analyze, load_inputs, verify_spec
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run


def write_analysis(directory, analysis):
    analysis["predictions"].to_csv(directory / "oof_predictions.csv", index=False)
    write_json(directory / "metrics.json", analysis["metrics"])
    write_json(directory / "oracle-diagnostic.json", analysis["oracle"])
    write_json(directory / "complementarity.json", analysis["complementarity"])
    for key, name in [("folds", "fold_metrics.csv"), ("subgroups", "subgroup_metrics.csv"),
                      ("bootstrap", "paired-bootstrap.csv"), ("disagreement_quartiles", "disagreement-quartiles.csv")]:
        pd.DataFrame(analysis[key]).to_csv(directory / name, index=False)
    for key in ("residual_correlation", "absolute_error_correlation"):
        analysis[key].to_csv(directory / f"{key}.csv", index_label="method")
    lines = ["# Stage 08A fixed 50/50 ConvNeXt ensemble", "", "1,727 development images; seed 20260903; historical holdout excluded.",
             "No weights are fitted or selected. Formula: 0.5 × DINOv3 + 0.5 × ImageNet, float64, no clipping.", "",
             "| Deployable method | OOF MAE | RMSE | R² | Macro MAE | 45+ macro MAE |",
             "| :-- | --: | --: | --: | --: | --: |"]
    for name, metrics in analysis["metrics"].items():
        lines.append(f"| {name} | {metrics['mae']:.4f} | {metrics['rmse']:.4f} | {metrics['r2']:.4f} | {metrics['macro_mae']:.4f} | {metrics['tail_45plus_macro_mae']:.4f} |")
    lines += ["", "## Predeclared paired comparisons", "", "Negative differences mean the fixed blend has lower MAE."]
    for row in analysis["bootstrap"]:
        lines.append(f"- fixed_50_50 − {row['reference']}: {row['mae_difference']:+.4f}, conditional group-bootstrap 95% CI [{row['conditional_ci95_low']:+.4f}, {row['conditional_ci95_high']:+.4f}].")
    oracle = analysis["oracle"]
    lines += ["", "## Label-informed oracle diagnostic", "",
              f"Best-of-two per-image oracle MAE: {oracle['metrics']['mae']:.4f}. This uses the true ages and is not deployable.",
              "Oracle results never select blend predictions or weights. Headroom does not prove a learnable gate exists.", "",
              "This oracle bounds hard selection between the two endpoints, not every weighted blend; averaging can beat both endpoints.", "",
              "Validation-selected development inputs and prior recipe exploration limit inference.",
              "Intervals condition on fitted predictions and omit training/selection uncertainty.",
              "This is the fixed-blend/complementarity branch of historical 08A; learned two/three-model weights are not run.", ""]
    (directory / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08a-fixed.yaml")
    parser.add_argument("--validate-inputs", action="store_true", help="Read-only parent OOF validation; do not calculate the new blend")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise SystemExit("Run from this project's root")
    spec, _ = verify_spec(args.spec)
    if args.validate_inputs:
        manifest, _, records = load_inputs(spec)
        print(json.dumps({"development_images": len(manifest), "validated_inputs": records}, indent=2))
        return
    if git_state()["dirty"]:
        raise SystemExit("Commit source and frozen protocol before analysis")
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
        with start_run(config, directory, "fixed-ensemble", spec["name"]) as run:
            write_json(directory / "wandb-run.json", {"id": run.id, "url": run.url})
            status.update(status="validating-inputs", run_id=run.id, wandb_url=run.url)
            update()
            manifest, predictions, inputs = load_inputs(spec)
            write_json(directory / "input-results.json", inputs)
            for record in inputs.values():
                run.use_artifact(record["artifact"], type="cross-validation")
            status["status"] = "analyzing"
            update()
            analysis = analyze(manifest, predictions, spec["seed"], spec["bootstrap_draws"])
            write_analysis(directory, analysis)
            for name, metrics in analysis["metrics"].items():
                run.summary.update({f"{name}/{key}": value for key, value in metrics.items() if value is not None})
            run.summary.update({"holdout_evaluated": False, "new_training_jobs": 0,
                                "weights_fitted": False, "diagnostic_oracle/deployable": False,
                                "diagnostic_oracle/mae": analysis["oracle"]["metrics"]["mae"],
                                "fixed_minus_dinov3_mae": analysis["metrics"][BLEND]["mae"] - analysis["metrics"][MODELS[0]]["mae"]})
            names = ["config.json", "provenance.json", "input-results.json", "oof_predictions.csv", "metrics.json",
                     "oracle-diagnostic.json", "complementarity.json", "fold_metrics.csv", "subgroup_metrics.csv",
                     "paired-bootstrap.csv", "disagreement-quartiles.csv", "residual_correlation.csv",
                     "absolute_error_correlation.csv", "report.md"]
            write_json(directory / "checksums.json", {name: file_hash(directory / name) for name in names})
            artifact = log_files(run, spec["name"], "cross-validation", [directory / name for name in names + ["checksums.json"]],
                                 metadata={"scope": SCOPE, "fixed_weights": [.5, .5], "oracle_deployable": False})
            artifact.wait()
            result = {"status": "complete", "scope": SCOPE, "run_id": run.id, "wandb_url": run.url,
                      "artifact": artifact.qualified_name, "holdout_evaluated": False, "new_training_jobs": 0,
                      "metrics": analysis["metrics"], "primary_comparison": analysis["bootstrap"][0]}
        write_json(directory / "upload.json", result)
        status["status"] = "verifying-cloud-restore"
        update()
        with (directory / "cloud-restore.log").open("a") as output:
            subprocess.run([sys.executable, "scripts/restore_run.py", result["run_id"]],
                           stdout=output, stderr=subprocess.STDOUT, check=True)
        restore = json.loads((Path("artifacts/restored") / result["run_id"] / "RESTORE_VERIFICATION.json").read_text())
        if not restore["all_sha256_match"] or restore["artifact"] != result["artifact"]:
            raise ValueError("Stage 08A cloud restore failed")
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
