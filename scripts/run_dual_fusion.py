"""Execute frozen CPU-only 08F fusion, restore it and verify independently."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
from dental_age.backbone_study import atomic_json
from dental_age.data import load_config
from dental_age.dual_fusion import (METHODS, SCOPE, analyze, load_inputs, predict_rule, verify_spec)
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.representation_cv import GLOBAL, DUAL
from dental_age.tracking import log_files, start_run

PAYLOADS = ["config.json", "provenance.json", "input-results.json", "oof_predictions.csv", "metrics.json",
    "split-audit.json", "meta-fit-details.json", "meta-rules.json", "fold_metrics.csv", "subgroup_metrics.csv",
    "paired-bootstrap.csv", "disagreement-quartiles.csv", "gate-behavior.csv", "oracle-diagnostics.json",
    "expert-diagnostics.json", "report.md"]


def write_analysis(directory, analysis):
    analysis["predictions"].to_csv(directory/"oof_predictions.csv", index=False)
    for key, filename in [("metrics", "metrics.json"), ("splits", "split-audit.json"),
            ("details", "meta-fit-details.json"), ("states", "meta-rules.json"),
            ("oracle", "oracle-diagnostics.json"), ("expert", "expert-diagnostics.json")]:
        write_json(directory/filename, analysis[key])
    for key, filename in [("folds", "fold_metrics.csv"), ("subgroups", "subgroup_metrics.csv"),
            ("bootstrap", "paired-bootstrap.csv"), ("quartiles", "disagreement-quartiles.csv"), ("behavior", "gate-behavior.csv")]:
        pd.DataFrame(analysis[key]).to_csv(directory/filename, index=False)
    frame = analysis["predictions"]
    for key, state in json.loads((directory/"meta-rules.json").read_text()).items():
        method, fold = key.split("/fold_")
        held = frame.loc[frame.cv_fold == int(fold)]
        prediction, weight = predict_rule(state, held[f"prediction_{GLOBAL}"], held[f"prediction_{DUAL}"])
        if (not np.allclose(prediction, held[f"prediction_{method}"], rtol=0, atol=1e-12)
                or not np.allclose(weight, held[f"dual_weight_{method}"], rtol=0, atol=1e-12)):
            raise ValueError("Saved portable JSON rule does not replay held predictions")
    lines = ["# Stage 08F cross-fitted global/dual fusion", "",
        "1,727 development images; five existing grouped folds; seed 20260903; CPU only.",
        "Four predeclared methods / 20 meta-rule fits. No image retraining or full-OOF refit.",
        "Primary: logistic disagreement gate minus fixed global/dual 50/50.", "",
        "| Method | OOF MAE | RMSE | Macro MAE | 45+ macro MAE |", "| :-- | --: | --: | --: | --: |"]
    for name, row in analysis["metrics"].items():
        lines.append(f"| {name} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['macro_mae']:.4f} | {row['tail_45plus_macro_mae']:.4f} |")
    lines += ["", "All four methods retained; no selected-best post-hoc test or deployable oracle.",
        "Conditional group-bootstrap intervals omit training/meta-fit/selection uncertainty; secondary tests are unadjusted.",
        "Direct held labels are excluded from each rule fit; base OOF dependencies and checkpoint selection remain.",
        "Validation-selected development estimates, not fully nested or an untouched test. Historical holdout excluded.", ""]
    (directory/"report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08f-fusion.yaml")
    parser.add_argument("--validate-inputs", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise SystemExit("Run from the project root")
    spec, parent = verify_spec(args.spec)
    if args.validate_inputs:
        manifest, _, inputs = load_inputs(spec, parent)
        print(json.dumps({"images": len(manifest), "verified_numeric_input_payloads": sum(r["restored_payloads"] for r in inputs.values()),
            "input_runs": [r["run_id"] for r in inputs.values()], "no_fitting": True}, indent=2))
        return
    if git_state()["dirty"]:
        raise SystemExit("Commit the scientific protocol before fitting")
    directory = Path(spec["output"])
    directory.mkdir(parents=True, exist_ok=False)
    status = {"name": spec["name"], "scope": SCOPE, "status": "starting", "started_at": utc_now(),
        "pid": os.getpid(), "new_training_jobs": 0, "gpu_training": False}
    def update():
        status["updated_at"] = utc_now()
        atomic_json(directory/"status.json", status)
    update()
    try:
        config = {**spec, "scope": SCOPE, "tracking": {**load_config("configs/baseline.yaml")["tracking"], "group": spec["name"]}}
        write_json(directory/"config.json", config)
        write_json(directory/"provenance.json", {"created_at": utc_now(), "git": git_state(), "environment": environment(),
            "source_sha256": spec["source_sha256"], "spec_sha256": file_hash(args.spec), "manifest_sha256": spec["manifest_sha256"],
            "scope": SCOPE, "meta_runtime": spec["meta_runtime"], "new_training_jobs": 0})
        with start_run(config, directory, "dual-fusion", spec["name"]) as run:
            write_json(directory/"wandb-run.json", {"id": run.id, "url": run.url})
            status.update(status="validating-inputs", run_id=run.id, wandb_url=run.url)
            update()
            manifest, controls, inputs = load_inputs(spec, parent)
            write_json(directory/"input-results.json", inputs)
            for record in inputs.values(): run.use_artifact(record["artifact"], type="cross-validation")
            status["status"] = "cross-fitting"
            update()
            analysis = analyze(manifest, controls)
            write_analysis(directory, analysis)
            for method, values in analysis["metrics"].items():
                run.summary.update({f"{method}/{key}": value for key, value in values.items() if value is not None})
            for record in analysis["details"]:
                run.log({"meta/held_fold": record["held_fold"], f"{record['method']}/fit_predict_seconds": record["fit_predict_seconds"]})
            primary = next(row for row in analysis["bootstrap"] if row["role"] == "primary")
            run.summary.update({"holdout_evaluated": False, "new_training_jobs": 0, "meta_rule_fits": 20,
                "primary_mae_difference": primary["mae_difference"]})
            write_json(directory/"checksums.json", {name: file_hash(directory/name) for name in PAYLOADS})
            artifact = log_files(run, spec["name"], "cross-validation", [directory/name for name in PAYLOADS+["checksums.json"]],
                metadata={"scope": SCOPE, "methods": METHODS, "meta_rule_fits": 20})
            artifact.wait()
            result = {"status": "complete", "scope": SCOPE, "run_id": run.id, "wandb_url": run.url,
                "artifact": artifact.qualified_name, "holdout_evaluated": False, "new_training_jobs": 0,
                "metrics": analysis["metrics"], "primary_comparison": primary}
        write_json(directory/"upload.json", result)
        status["status"] = "verifying-cloud-restore"
        update()
        with (directory/"cloud-restore.log").open("a") as output:
            subprocess.run([sys.executable, "scripts/restore_run.py", result["run_id"]], stdout=output, stderr=subprocess.STDOUT, check=True)
        write_json(directory/"result.json", result)
        status["status"] = "independent-verification"
        update()
        with (directory/"independent-verification.log").open("a") as output:
            subprocess.run([sys.executable, "scripts/verify_dual_fusion.py", "--spec", args.spec,
                "--output", str(directory/"verification.json")], stdout=output, stderr=subprocess.STDOUT, check=True)
        status.update(status="complete", completed_at=utc_now(), result=result)
        update()
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as error:
        status.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at=utc_now())
        update()
        raise


if __name__ == "__main__":
    main()
