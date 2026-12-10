"""Read-only fold-0 revalidation and fitting-recipe parity before CV continuation."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.backbones import weight_record
from dental_age.convnext_lr import validate_followup
from dental_age.convnext_lr_cv import cv_config, scientific_recipe, validate_cv_fold, verify_cv
from dental_age.cross_validation import _same_metrics
from dental_age.data import load_development
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/convnext-lr-cv.yaml")
    parser.add_argument("--output", default="configs/convnext-lr-cv-reuse.json")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Reuse audit requires committed sources at project root")
    output = Path(args.output)
    if output.exists() or not output.resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit("Use a new report inside this project; never overwrite completed evidence")
    spec, parent, study = verify_cv(args.spec, require_reuse=False)
    config = cv_config(args.spec, spec["models"][0], 0, require_reuse=False)
    manifest, _, _ = load_development(config["data"]["prepared_dir"])
    proof = {"created_at": utc_now(), "source_git": git_state(), "environment": environment(),
             "source_sha256": spec["source_sha256"], "source_followup_sha256": spec["source_followup_sha256"],
             "development_manifest_sha256": file_hash(Path(config["data"]["prepared_dir"]) / "development.csv"),
             "seed": spec["seed"], "models": {}, "pretrained_bytes_rehashed": True,
             "unchanged_trainer_sha256": file_hash("src/dental_age/convnext_lr_training.py"),
             "no_new_gpu_updates": True, "all_passed": False}
    for model in spec["models"]:
        original_config = cv_config(args.spec, model, 0, require_reuse=False)
        directory = Path(spec["fold0"][model]["directory"])
        original = validate_followup(directory, original_config, manifest)
        continued, predictions = validate_cv_fold(directory, original_config, manifest)
        if not _same_metrics(original["metrics"], continued["metrics"]) or original["best_epoch"] != continued["best_epoch"]:
            raise ValueError("Generic CV validator changed the completed fold-0 result")
        pretrained = weight_record(model, study["weights"])
        restored = Path("artifacts/restored") / original["run_id"]
        restore = json.loads((restored / "RESTORE_VERIFICATION.json").read_text())
        if not restore["all_sha256_match"] or restore["artifact"] != original["artifact"]:
            raise ValueError("Wrong fold-0 cloud restore proof")
        sums = json.loads((restored / "checksums.json").read_text())
        for name, expected in sums.items():
            path = (restored / name).resolve()
            if not path.is_relative_to(restored.resolve()) or file_hash(path) != expected:
                raise ValueError("Restored fold-0 payload changed")
        fold_controls = []
        for fold in spec["folds"]:
            config = cv_config(args.spec, model, fold, require_reuse=False)
            if scientific_recipe(config) != scientific_recipe(original_config):
                raise ValueError("CV fitting recipe differs from the reused fold")
            train = manifest.loc[manifest.cv_fold != fold]
            fold_controls.append({"fold": fold, "seed": config["seed"], "train_n": len(train),
                                  "validation_n": int((manifest.cv_fold == fold).sum()),
                                  "target_mean": float(train.age_years.mean()), "target_std_ddof1": float(train.age_years.std(ddof=1)),
                                  "fitting_recipe_equal": True})
        proof["models"][model] = {"fold0": continued, "pretrained_sha256": pretrained["sha256"],
                                  "cloud_restore_payloads": len(sums), "cloud_restore_all_sha256_match": True,
                                  "fold_controls": fold_controls}
        print(json.dumps({"model": model, "fold0_mae": continued["metrics"]["mae"], "recipe_parity_folds": 5,
                          "restored_payloads": len(sums)}), flush=True)
    proof["all_passed"] = True
    write_json(output, proof)
    print(output, flush=True)


if __name__ == "__main__":
    main()
