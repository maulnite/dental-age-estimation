"""Run committed 08D CPU screening, back up numeric rules and verify cloud restore."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[variable] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd

from dental_age.backbone_study import atomic_json
from dental_age.data import load_config
from dental_age.expert_gating import (METHODS, PRIMARY, SCOPE, analyze, load_inputs,
    make_meta_folds, membership_hash, predict_rule, verify_spec)
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run


def write_analysis(directory, analysis):
    frame = analysis["predictions"]
    frame.to_csv(directory/"validation_predictions.csv", index=False)
    for key, filename in {"metrics": "metrics.json", "states": "meta-rules.json", "details": "meta-fit-details.json",
            "splits": "split-audit.json", "oracle": "hard-oracle.json"}.items():
        write_json(directory/filename, analysis[key])
    states = json.loads((directory/"meta-rules.json").read_text())
    for key, state in states.items():
        method, fold = key.split("/fold_")
        rows = frame.loc[frame.meta_fold == int(fold)]
        prediction, weight = predict_rule(state, rows.prediction_stretch_256, rows.prediction_dualview_320)
        if (not np.allclose(prediction, rows[f"prediction_{method}"], rtol=0, atol=1e-12)
                or not np.allclose(weight, rows[f"dual_weight_{method}"], rtol=0, atol=1e-12)):
            raise ValueError("Serialized gate cannot replay held predictions")
    for key, filename in {"folds": "meta_fold_metrics.csv", "subgroups": "subgroup_metrics.csv",
            "bootstrap": "paired-bootstrap.csv", "behavior": "gate-behavior.csv"}.items():
        pd.DataFrame(analysis[key]).to_csv(directory/filename, index=False)
    lines = ["# Stage 08D grouped expert-gating screening", "",
        "345 development fold-0 rows; five grouped meta folds; seed 20260903; CPU only.",
        "Two saved image experts, fixed 50/50 and four cross-fitted rules (20 fits).",
        "Gate inputs use expert predictions only; held target labels never enter their gate fit.", "",
        "| Method | MAE | RMSE | Macro MAE | 45+ macro MAE |",
        "| :-- | --: | --: | --: | --: |"]
    for method, metrics in analysis["metrics"].items():
        lines.append(f"| {method} | {metrics['mae']:.4f} | {metrics['rmse']:.4f} | {metrics['macro_mae']:.4f} | {metrics['tail_45plus_macro_mae']:.4f} |")
    lines += ["", "Primary: cf_sigmoid_gate minus cf_global_weight, frozen before fitting.", ""]
    for row in analysis["bootstrap"]:
        lines.append(f"- {row['candidate']} minus {row['reference']} ({row['role']}): {row['mae_difference']:+.4f}, conditional CI [{row['conditional_ci95_low']:+.4f}, {row['conditional_ci95_high']:+.4f}].")
    lines += ["", "All methods retained; no winner selection or full-data refit.",
        "Hard endpoint oracle is label-using and nondeployable; it does not bound arbitrary blends.",
        "Conditional intervals omit image/gate fitting and earlier selection uncertainty; secondary comparisons are unadjusted.",
        "Base checkpoints were selected using this same fold's labels. Meta cross-fitting does not make it unseen or fully nested.",
        "This is screening on one development fold, not five-fold image OOF. Historical holdout and new image training are excluded.", ""]
    (directory/"report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08d-gating.yaml")
    parser.add_argument("--validate-inputs", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise SystemExit("Run from the project root")
    spec, parent = verify_spec(args.spec)
    if args.validate_inputs:
        frame, _, records = load_inputs(spec, parent)
        frame = make_meta_folds(frame)
        if membership_hash(frame) != spec["meta_assignment_sha256"]:
            raise ValueError("Frozen meta assignment differs")
        print(json.dumps({"images": len(frame), "groups": int(frame.group_id.nunique()),
            "meta_fold_counts": frame.meta_fold.value_counts().sort_index().to_dict(),
            "meta_assignment_sha256": membership_hash(frame), "inputs": records}, indent=2))
        return
    if git_state()["dirty"]:
        raise SystemExit("Commit sources and the frozen specification before fitting")
    directory = Path(spec["output"])
    directory.mkdir(parents=True, exist_ok=False)
    status = {"status": "starting", "scope": SCOPE, "started_at": utc_now(), "gpu_training": False, "new_training_jobs": 0}

    def update():
        status["updated_at"] = utc_now()
        atomic_json(directory/"status.json", status)

    update()
    try:
        config = {**spec, "scope": SCOPE, "tracking": {**load_config("configs/baseline.yaml")["tracking"], "group": spec["name"]}}
        write_json(directory/"config.json", config)
        write_json(directory/"provenance.json", {"created_at": utc_now(), "git": git_state(), "environment": environment(),
            "source_sha256": spec["source_sha256"], "spec_sha256": file_hash(args.spec), "manifest_sha256": spec["manifest_sha256"],
            "meta_assignment_sha256": spec["meta_assignment_sha256"], "scope": SCOPE, "new_training_jobs": 0})
        with start_run(config, directory, "expert-gating", spec["name"]) as run:
            write_json(directory/"wandb-run.json", {"id": run.id, "url": run.url})
            frame, bases, records = load_inputs(spec, parent)
            frame = make_meta_folds(frame)
            if membership_hash(frame) != spec["meta_assignment_sha256"]:
                raise ValueError("Frozen grouped meta assignment changed")
            write_json(directory/"input-results.json", records)
            for name, record in records.items():
                run.use_artifact(record["artifact"], type="cross-validation" if name == "representation_summary" else "model")
            status["status"] = "fitting-meta-rules"
            update()
            started = time.monotonic()
            analysis = analyze(frame, bases["stretch_256"], bases["dualview_320"])
            fit_seconds = time.monotonic()-started
            write_analysis(directory, analysis)
            for name, values in analysis["metrics"].items():
                run.summary.update({f"{name}/{key}": value for key, value in values.items() if value is not None})
            primary = next(row for row in analysis["bootstrap"] if row["role"] == "primary")
            run.summary.update({"meta_rule_fits": 20, "fit_analysis_seconds": fit_seconds,
                "new_training_jobs": 0, "holdout_evaluated": False, "primary_mae_difference": primary["mae_difference"],
                "diagnostic_hard_oracle_mae": analysis["oracle"]["metrics"]["mae"]})
            names = ["config.json", "provenance.json", "input-results.json", "validation_predictions.csv", "metrics.json",
                "meta-rules.json", "meta-fit-details.json", "split-audit.json", "hard-oracle.json",
                "meta_fold_metrics.csv", "subgroup_metrics.csv", "paired-bootstrap.csv", "gate-behavior.csv", "report.md"]
            write_json(directory/"checksums.json", {name: file_hash(directory/name) for name in names})
            artifact = log_files(run, spec["name"], "cross-validation", [directory/name for name in names+["checksums.json"]],
                metadata={"scope": SCOPE, "methods": METHODS, "seed": spec["seed"], "meta_rule_fits": 20})
            artifact.wait()
            result = {"status": "complete", "scope": SCOPE, "run_id": run.id, "wandb_url": run.url,
                "artifact": artifact.qualified_name, "holdout_evaluated": False, "new_training_jobs": 0,
                "fit_analysis_seconds": fit_seconds, "metrics": analysis["metrics"], "primary_comparison": primary}
        write_json(directory/"upload.json", result)
        status["status"] = "verifying-cloud-restore"
        update()
        with (directory/"cloud-restore.log").open("a") as output:
            subprocess.run([sys.executable, "scripts/restore_run.py", result["run_id"]], stdout=output, stderr=subprocess.STDOUT, check=True)
        restore = json.loads((Path("artifacts/restored")/result["run_id"]/"RESTORE_VERIFICATION.json").read_text())
        if not restore["all_sha256_match"] or restore["artifact"] != result["artifact"]:
            raise ValueError("08D cloud restore failed")
        write_json(directory/"result.json", result)
        status.update(status="complete", completed_at=utc_now(), restore_verified_files=restore["verified_files"], result=result)
        update()
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as error:
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        update()
        raise


if __name__ == "__main__":
    main()
