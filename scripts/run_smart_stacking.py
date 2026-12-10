"""Run the committed CPU-only smart-stacking study and restore its bundle."""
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
import numpy as np
import joblib

from dental_age.backbone_study import atomic_json
from dental_age.smart_stacking import METHODS, SCOPE, analyze, load_inputs, predict_meta, verify_spec
from dental_age.data import load_config
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run


def write_analysis(directory, analysis):
    analysis["predictions"].to_csv(directory / "oof_predictions.csv", index=False)
    write_json(directory / "metrics.json", analysis["metrics"])
    write_json(directory / "split-audit.json", analysis["splits"])
    write_json(directory / "meta-fit-details.json", analysis["details"])
    joblib.dump(analysis["states"], directory / "meta-models.joblib", compress=3)
    restored = joblib.load(directory / "meta-models.joblib")
    frame = analysis["predictions"]
    from dental_age.three_model_ensemble import MODELS_THREE
    for key, state in restored.items():
        method, fold = key.split("/fold_")
        rows = frame.loc[frame.cv_fold == int(fold)]
        bases = {name: rows[f"prediction_{name}"].to_numpy() for name in MODELS_THREE}
        actual = predict_meta(state, bases)
        if not np.allclose(actual, rows[f"prediction_{method}"], rtol=0, atol=1e-12):
            raise ValueError("Saved meta-model cannot reproduce its held predictions")
    for key, name in [("folds", "fold_metrics.csv"), ("subgroups", "subgroup_metrics.csv"),
                      ("bootstrap", "paired-bootstrap.csv"), ("quartiles", "disagreement-quartiles.csv")]:
        pd.DataFrame(analysis[key]).to_csv(directory / name, index=False)
    lines = ["# Stage 08B smart stacking and predicted-age gating", "",
             "1,727 development rows; five frozen folds; seed 20260903; CPU only; no image training.",
             "Six predeclared methods, 30 held-fold meta-fits; existing 08A controls reused.",
             "All features derive from base predictions. Age routing uses predicted mean age.", "",
             "| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE | Composite |",
             "| :-- | --: | --: | --: | --: | --: |"]
    for name, row in analysis["metrics"].items():
        lines.append(f"| {name} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['macro_mae']:.4f} | {row['tail_45plus_macro_mae']:.4f} | {row['composite']:.4f} |")
    lines += ["", "## Frozen comparisons", ""]
    for row in analysis["bootstrap"]:
        lines.append(f"- {row['candidate']} − {row['reference']} ({row['role']}): {row['mae_difference']:+.4f}, conditional 95% CI [{row['conditional_ci95_low']:+.4f}, {row['conditional_ci95_high']:+.4f}].")
    lines += ["", "Primary: logistic gate minus fixed 50/50, chosen before fitting.",
              "All methods retained; no best-method selection or global refit.",
              "Intervals condition on fitted predictions, omit model/meta-fitting/selection uncertainty and are not multiplicity-adjusted.",
              "Cross-fitting excludes direct held labels; base OOF dependencies/checkpoint selection remain. This is not fully nested evaluation.",
              "EfficientNet retains its different base recipe. Historical holdout remains excluded.", ""]
    (directory / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08b-smart.yaml")
    parser.add_argument("--validate-inputs", action="store_true", help="Read-only input verification; no new weight fitting")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise SystemExit("Run from this project's root")
    spec, parent, previous, fixed = verify_spec(args.spec)
    if args.validate_inputs:
        manifest, _, _, records = load_inputs(spec, parent, previous, fixed)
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
        with start_run(config, directory, "smart-stacking", spec["name"]) as run:
            write_json(directory / "wandb-run.json", {"id": run.id, "url": run.url})
            status.update(status="validating-inputs", run_id=run.id, wandb_url=run.url)
            update()
            manifest, predictions, controls, inputs = load_inputs(spec, parent, previous, fixed)
            write_json(directory / "input-results.json", inputs)
            for record in inputs.values():
                run.use_artifact(record["artifact"], type="cross-validation")
            status["status"] = "cross-fitting"
            update()
            analysis = analyze(manifest, predictions, controls, spec["seed"], spec["bootstrap_draws"])
            write_analysis(directory, analysis)
            for name, metrics in analysis["metrics"].items():
                run.summary.update({f"{name}/{key}": value for key, value in metrics.items() if value is not None})
            run.summary.update({"holdout_evaluated": False, "new_training_jobs": 0, "meta_rule_fits": 30,
                                "primary_mae_difference": next(r for r in analysis["bootstrap"] if r["role"] == "primary")["mae_difference"]})
            names = ["config.json", "provenance.json", "input-results.json", "oof_predictions.csv", "metrics.json",
                     "split-audit.json", "meta-fit-details.json", "meta-models.joblib", "fold_metrics.csv",
                     "subgroup_metrics.csv", "paired-bootstrap.csv", "disagreement-quartiles.csv", "report.md"]
            write_json(directory / "checksums.json", {name: file_hash(directory / name) for name in names})
            artifact = log_files(run, spec["name"], "cross-validation", [directory / name for name in names + ["checksums.json"]],
                                 metadata={"scope": SCOPE, "methods": METHODS, "base_training_seed": spec["seed"], "meta_rule_fits": 30})
            artifact.wait()
            result = {"status": "complete", "scope": SCOPE, "run_id": run.id, "wandb_url": run.url,
                      "artifact": artifact.qualified_name, "holdout_evaluated": False, "new_training_jobs": 0,
                      "metrics": analysis["metrics"], "primary_comparison": next(row for row in analysis["bootstrap"] if row["role"] == "primary")}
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
