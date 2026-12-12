"""Replay historical 08G/08G.1 metrics, guardrails and immutable checkpoint lineage."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]: os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
import torch
from dental_age.cross_validation import named_metrics
from dental_age.data import load_config, load_development
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run

ROOT = Path("artifacts/recovered-kaggle")
OLD_G = ROOT/"08g-tail-audit-20261212/dental_age_08g_tailaware_gradcam"
OLD_G1 = ROOT/"08g1/dental_age_08g1_staged_tail_gradcam"
SCOPE = "historical-tail-specialization-audit"


def guard(candidate, base):
    return {"mae_ok": candidate["MAE"] <= base["MAE"]+.25,
        "rmse_ok": candidate["RMSE"] <= base["RMSE"]+.4,
        "macro_ok": candidate["MacroMAE"] <= base["MacroMAE"]+.35,
        "r2_ok": candidate["R2"] >= base["R2"]-.08,
        "pred_std_ok": candidate["prediction_std"] >= max(3., .6*base["prediction_std"])}


def legacy_metrics(frame, column):
    m = named_metrics(frame.age_years, frame[column])
    return {"MAE": m["mae"], "RMSE": m["rmse"], "R2": m["r2"], "MacroMAE": m["macro_mae"],
        "AdultTailMAE": m["historical_tail_30plus_macro_mae"], "prediction_std": m["prediction_std"]}


def close(a, b):
    assert np.allclose(a, b, rtol=0, atol=1e-9), "Historical numeric replay differs"


def aligned(path, manifest):
    f = pd.read_csv(path)
    assert len(f) == len(manifest) and not f.sample_id.duplicated().any() and set(f.sample_id) == set(manifest.sample_id)
    f = f.set_index("sample_id").loc[manifest.sample_id].reset_index()
    for key, expected in [("fold", "cv_fold"), ("source", "source"), ("age_bin", "age_bin"), ("age_years", "age_years")]:
        assert np.array_equal(f[key], manifest[expected]), key
    return f


def selected_epoch(history, value_column):
    best, selected = float("inf"), None
    for row in history.to_dict("records"):
        if row[value_column] < best-1e-4: best, selected = row[value_column], int(row.get("phase_epoch", row.get("epoch")))
    return selected


def source_facts():
    facts = {}
    for name, config_cell, training_cell, offset in [
            ("08g-tailaware-dualview-oof-gradcam-wandb", 26, 34, 3800),
            ("08g1-staged-tail-specialization-guardrails-gradcam", 27, 37, 4800)]:
        notebook = json.loads((Path("notebooks/archive")/(name+".ipynb")).read_text())
        constants = {}
        for node in ast.parse("".join(notebook["cells"][config_cell]["source"])).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                try: constants[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError): pass
        training = ast.unparse(ast.parse("".join(notebook["cells"][training_cell]["source"])))
        assert f"run_seed = SEED + {offset} + fold" in training
        assert constants["PHYSICAL_BATCH"] == 4 and constants["ACCUM_STEPS"] == 4
        assert constants.get("BACKBONE_LR", constants.get("BASE_BACKBONE_LR")) == 3e-5
        tail_cell = 24
        metric_source = ast.unparse(ast.parse("".join(notebook["cells"][tail_cell]["source"])))
        assert "TAIL_BINS = ['30–45', '45–60', '60+']" in metric_source
        facts[name] = {"configuration_constants": constants, "training_seed_expression": f"SEED+{offset}+fold",
            "historical_tail_starts_at_30": True}
        if "08g1" in name:
            cam = ast.unparse(ast.parse("".join(notebook["cells"][58]["source"])))
            train_all = ast.unparse(ast.parse("".join(notebook["cells"][39]["source"])))
            assert "CHECKPOINT_PATHS[int(fold)] = final_path" in train_all
            assert "checkpoint_path = CHECKPOINT_PATHS[fold]" in cam
            assert "load_checkpoint_model(checkpoint_path)" in cam
            facts[name]["gradcam_checkpoint_lookup"] = "CHECKPOINT_PATHS[fold], populated from final_path"
    return facts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/tail-legacy-audit-v1")
    args = parser.parse_args()
    if git_state()["dirty"] or Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise SystemExit("Audit committed sources from project root")
    output = Path(args.output)
    if not output.resolve().is_relative_to(Path.cwd().resolve()/"runs"):
        raise SystemExit("Output must stay inside project runs/")
    output.mkdir(parents=True, exist_ok=False)
    paths = ["scripts/audit_tail_legacy.py", "src/dental_age/metrics.py", "src/dental_age/cross_validation.py",
        "src/dental_age/data.py", "src/dental_age/provenance.py", "src/dental_age/tracking.py",
        "docs/recovery-verification.json", "notebooks/archive/08g-tailaware-dualview-oof-gradcam-wandb.ipynb",
        "notebooks/archive/08g1-staged-tail-specialization-guardrails-gradcam.ipynb"]
    sources = {p: file_hash(p) for p in paths}
    config = {"name": output.name, "scope": SCOPE, "seed": 20260903,
        "tracking": {**load_config("configs/baseline.yaml")["tracking"], "group": "tail-specialization-audit-v1"}}
    with start_run(config, output, "historical-audit", config["name"]) as run:
        run.use_artifact("orieabyanm-brawijaya-university/orie-dental-age-estimation/historical-kaggle-recovery-20261207:v0")
        manifest, _, _ = load_development("data/processed/legacy-v2", verify_images=False)
        g = aligned(OLD_G/"08g_tail_oof_predictions.csv", manifest)
        g1 = aligned(OLD_G1/"08g1_staged_oof_predictions.csv", manifest)
        results = pd.read_csv(OLD_G1/"08g1_fold_results.csv")
        history = pd.read_csv(OLD_G1/"08g1_histories.csv")
        g_history = pd.read_csv(OLD_G/"08g_tail_histories.csv")
        g_results = pd.read_csv(OLD_G/"08g_tail_fold_results.csv")
        rows = []
        checkpoint_pins = json.loads(Path("docs/recovery-verification.json").read_text())["checkpoint_files"]
        for pin in checkpoint_pins:
            path = ROOT/pin["path"]
            assert path.stat().st_size == pin["bytes"] and file_hash(path) == pin["sha256"]
        for fold in range(5):
            mask = manifest.cv_fold.to_numpy() == fold
            raw = legacy_metrics(g.loc[mask], "tail_prediction")
            row_g = g_results.loc[g_results.fold == fold].iloc[0]
            for key in ["MAE", "RMSE", "R2", "MacroMAE", "AdultTailMAE"]: close(raw[key], row_g[key])
            h = g_history.loc[g_history.fold == fold]
            close(h.tail_selection_score, .4*h.MAE+.2*h.MacroMAE+.4*h.AdultTailMAE)
            assert selected_epoch(h, "tail_selection_score") == row_g.best_epoch
            row = results.loc[results.fold == fold].iloc[0]
            base = legacy_metrics(g1.loc[mask], "base_prediction")
            candidate = legacy_metrics(g1.loc[mask], "specialist_candidate_prediction")
            for key in base: close(base[key], row["base_"+key])
            for key in ["MAE", "MacroMAE", "AdultTailMAE"]: close(candidate[key], row["specialist_candidate_"+key])
            h = history.loc[(history.fold == fold)&(history.phase == "base")]
            close(h.selection_score, .5*h.MAE+.5*h.MacroMAE)
            assert selected_epoch(h, "selection_score") == row.base_best_epoch
            h = history.loc[(history.fold == fold)&(history.phase == "specialist")]
            assert h.phase_epoch.tolist() == [1, 2, 3, 4, 5]
            close(h.selection_score, .25*h.MAE+.15*h.MacroMAE+.6*h.AdultTailMAE)
            best, best_epoch, safe_count, eligible_count = float("inf"), None, 0, 0
            checks_per_epoch = []
            for candidate_row in h.to_dict("records"):
                checks = guard(candidate_row, base)
                safe = all(checks.values())
                assert safe == bool(candidate_row["safe_candidate"])
                for key, value in checks.items(): assert value == bool(candidate_row[key])
                gain = base["AdultTailMAE"]-candidate_row["AdultTailMAE"]
                safe_count += int(safe)
                eligible_count += int(safe and gain >= .1)
                if safe and candidate_row["selection_score"] < best-1e-4:
                    best, best_epoch = candidate_row["selection_score"], candidate_row["phase_epoch"]
                checks_per_epoch.append({"epoch": candidate_row["phase_epoch"], "safe": safe, "historical_30plus_tail_gain": gain, "checks": checks})
            assert best_epoch == row.specialist_best_epoch
            accept = all(guard(candidate, base).values()) and base["AdultTailMAE"]-candidate["AdultTailMAE"] >= .1
            assert not accept and row.accepted_stage == "base" and eligible_count == 0
            assert np.array_equal(g1.loc[mask, "base_prediction"], g1.loc[mask, "tail_prediction"])
            states = {}
            for role, pattern in [("base", f"08g1_fold{fold}_BASE_best_fp16.pt"),
                    ("final", f"08g1_fold{fold}_FINAL_base_fp16.pt"), ("candidate", f"08g1_fold{fold}_SPECIALIST_candidate_fp16.pt")]:
                payload = torch.load(OLD_G1/"checkpoints"/pattern, map_location="cpu")
                assert payload["fold"] == fold and all(torch.isfinite(t).all() for t in payload["state_dict"].values())
                states[role] = payload["state_dict"]
            assert states["base"].keys() == states["final"].keys() == states["candidate"].keys()
            assert all(torch.equal(t, states["final"][k]) for k, t in states["base"].items())
            changed = sum(not torch.equal(t, states["candidate"][k]) for k, t in states["base"].items())
            assert changed > 0
            rows.append({"fold": fold, "legacy08g_metrics": named_metrics(g.loc[mask, "age_years"], g.loc[mask, "tail_prediction"]),
                "legacy08g1_base_metrics": named_metrics(g1.loc[mask, "age_years"], g1.loc[mask, "base_prediction"]),
                "legacy08g1_candidate_metrics": named_metrics(g1.loc[mask, "age_years"], g1.loc[mask, "specialist_candidate_prediction"]),
                "candidate_epoch": int(best_epoch), "safe_epochs": safe_count, "safe_and_tail_qualified_epochs": eligible_count,
                "all_epoch_guard_checks": checks_per_epoch, "final_equals_base_predictions_and_tensors": True,
                "candidate_changed_state_tensors": changed, "accepted_stage": "base"})
        selection = pd.read_csv(OLD_G1/"08g1_gradcam_selection.csv")
        spatial = pd.read_csv(OLD_G1/"08g1_gradcam_spatial_stats.csv")
        metadata = manifest.set_index("sample_id")
        assert set(selection.sample_id) == set(spatial.sample_id)
        for frame in [selection, spatial]:
            assert not frame.sample_id.duplicated().any()
            assert np.array_equal(frame.fold.to_numpy(), metadata.loc[frame.sample_id, "cv_fold"].to_numpy())
        assert spatial.accepted_stage.eq("base").all()
        close(spatial.oof_tail_prediction, g1.set_index("sample_id").loc[spatial.sample_id, "tail_prediction"])
        numeric_inputs = [OLD_G/"08g_tail_oof_predictions.csv", OLD_G/"08g_tail_histories.csv", OLD_G/"08g_tail_fold_results.csv",
            OLD_G1/"08g1_staged_oof_predictions.csv", OLD_G1/"08g1_histories.csv", OLD_G1/"08g1_fold_results.csv",
            OLD_G1/"08g1_gradcam_selection.csv", OLD_G1/"08g1_gradcam_spatial_stats.csv"]
        report = {"created_at": utc_now(), "all_passed": True, "scope": SCOPE, "git": git_state(), "environment": environment(),
            "source_sha256": sources, "manifest_sha256": file_hash("data/processed/legacy-v2/development.csv"),
            "static_source_facts": source_facts(),
            "development_images": len(manifest), "groups": int(manifest.group_id.nunique()), "folds": rows,
            "legacy08g_oof_metrics": named_metrics(g.age_years, g.tail_prediction),
            "legacy08g1_oof_metrics": named_metrics(g1.age_years, g1.tail_prediction),
            "specialist_safe_epochs": sum(row["safe_epochs"] for row in rows), "specialist_epochs": 25,
            "specialist_accepted_folds": 0, "checkpoint_sha256_pins_verified": len(checkpoint_pins),
            "gradcam_selected_cases": len(spatial), "gradcam_membership_and_fallback_records_match": True,
            "historical_gradcam_uses_final_checkpoint_by_fold_static_source_review": True,
            "legacy_tail_definition": "macro MAE over 30-45,45-60,60+; not 45plus",
            "collapse_cause": "not established; histories have no optimizer-update or AMP-skip counters",
            "new_training_jobs": 0, "holdout_evaluated": False,
            "numeric_inputs_sha256": {str(path): file_hash(path) for path in numeric_inputs}}
        write_json(output/"audit.json", report)
        write_json(output/"checkpoint-pins.json", checkpoint_pins)
        files = [output/"audit.json", output/"checkpoint-pins.json"]
        for path in numeric_inputs[:3]:
            destination = output/path.name
            destination.write_bytes(path.read_bytes())
            files.append(destination)
        write_json(output/"checksums.json", {path.name: file_hash(path) for path in files})
        run.summary.update({"development_images": 1727, "historical_specialist_accepted_folds": 0,
            "historical_safe_specialist_epochs": report["specialist_safe_epochs"], "checkpoint_pins_verified": 15,
            "legacy08g_oof_mae": report["legacy08g_oof_metrics"]["mae"], "new_training_jobs": 0})
        artifact = log_files(run, config["name"], "cross-validation", files+[output/"checksums.json"], metadata={"scope": SCOPE})
        artifact.wait()
        result = {"status": "complete", "scope": SCOPE, "run_id": run.id, "wandb_url": run.url,
            "artifact": artifact.qualified_name, "holdout_evaluated": False}
    write_json(output/"result.json", result)
    with (output/"restore.log").open("a") as log:
        subprocess.run([sys.executable, "scripts/restore_run.py", result["run_id"]], stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps({"result": result, "all_passed": True, "specialist_safe_epochs": report["specialist_safe_epochs"],
        "specialist_accepted_folds": 0, "checkpoint_pins_verified": 15}, indent=2))


if __name__ == "__main__": main()
