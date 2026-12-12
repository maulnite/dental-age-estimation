"""CPU reconstruction of normalization/raw/style comparisons using the frozen model verifier."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]: os.environ[key] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import pandas as pd
import torch

from verify_iium_lr_repair import verify_model, independent_pairs
from verify_cross_site import restore, same, valid_frame, compare_metrics, independent_metrics, source_proof
from dental_age.cross_site import SCOPE
from dental_age.normalization_screen import PREFLIGHT, SPEC, SUMMARY, resolved_config, require_normalization_change, scientific_changes, verify_spec
from dental_age.provenance import file_hash, utc_now, write_json
from dental_age.intensity_normalization import runtime
from dental_age.tracking import configure_storage


def main(path):
    torch.set_num_threads(4)
    spec, _, control_config = verify_spec(path)
    batch = Path(spec["output"])
    assert json.loads((batch/"status.json").read_text())["status"] in {"independent-verification", "complete"}
    frame = pd.read_csv("data/processed/legacy-v2/development.csv")
    assert len(frame) == 1727 and frame.role.eq("development").all() and not frame.outer_fold.eq(0).any()
    _, preflight_record = restore(spec["preflight"]["directory"], PREFLIGHT, spec["preflight"])
    preflight = json.loads(Path(spec["preflight"]["path"]).read_text())
    config = resolved_config(path)
    require_normalization_change(control_config, config)
    candidate, record, predictions, provenance, history = verify_model(batch/"model", config, spec, frame, preflight)
    control, control_record = restore(spec["control"]["directory"], SCOPE, spec["control"])
    style, style_record = restore(spec["style_reference"]["directory"], SCOPE, spec["style_reference"])
    assert provenance["environment"]["intensity_preprocessing"] == spec["preprocessing_runtime"] == runtime()
    summary, summary_record = restore(batch/"aggregate", SUMMARY)
    summary_provenance = json.loads((batch/"aggregate/provenance.json").read_text())
    source_proof(summary_provenance, spec)
    assert summary_provenance["spec_sha256"] == file_hash(path)
    assert json.loads((batch/"aggregate/config.json").read_text())["spec"] == spec
    comparison = json.loads((batch/"aggregate/comparison.json").read_text())
    assert comparison["scientific_changes"] == scientific_changes(control_config, config)
    assert comparison["metrics"] == {"control": control["metrics"], "candidate": candidate["metrics"], "style_reference": style["metrics"]}
    intervals = []
    for role, filename in [("source_validation", "source-validation-predictions.csv"), ("target", "target-predictions.csv")]:
        for reference, key, saved_result in [("raw","control",control),("style","style_reference",style)]:
            prior = pd.read_csv(Path(spec[key]["directory"])/filename)
            valid_frame(prior, predictions[role])
            compare_metrics(independent_metrics(prior.age_years.to_numpy(), prior.prediction.to_numpy()), saved_result["metrics"][role]["model"])
            rows = independent_pairs(predictions[role], predictions[role].prediction.to_numpy(), prior.prediction.to_numpy(), role)
            for row in rows:
                row["role"] = "primary" if reference == "raw" and role == "target" and row["metric"] == "macro_mae" else "secondary"
                row["reference"] = reference
            intervals.extend(rows)
    assert len(comparison["paired_comparisons"]) == len(intervals) == 8
    for left, right in zip(comparison["paired_comparisons"], intervals):
        assert left.keys() == right.keys()
        for key, value in right.items():
            if isinstance(value, (str,int,bool)): assert left[key] == value
            else: same(left[key], value)
    model = candidate["metrics"]["source_validation"]["model"]
    gain = candidate["metrics"]["source_validation"]["source_median"]["mae"]-model["mae"]
    guards = comparison["source_recovery"]
    same(guards["gain_vs_source_training_median"], gain)
    assert guards["prediction_std_guard_passed"] == (model["prediction_std"] >= 1.)
    assert guards["mae_gain_guard_passed"] == (gain >= .5)
    assert guards["recovered_by_registered_source_criteria"] == (model["prediction_std"] >= 1. and gain >= .5)
    assert guards["source_only"] and not guards["used_for_checkpoint_selection"] and not guards["automatic_promotion"]
    configure_storage()
    import wandb
    api = wandb.Api(api_key=Path(".secrets/wandb-api-key").read_text().strip(), timeout=30)
    records = [preflight_record, control_record, style_record, record, summary_record]
    cloud = {r["run_id"]:api.run("orieabyanm-brawijaya-university/orie-dental-age-estimation/"+r["run_id"]).state for r in records}
    assert all(state == "finished" for state in cloud.values())
    proof = {"all_passed": True, "verified_at": utc_now(), "scope": SUMMARY, "run_id": summary["run_id"],
        "wandb_url": summary["wandb_url"], "model_run_id": candidate["run_id"],
        "clean_source_commit": provenance["git"]["commit"], "source_sha256": provenance["source_sha256"],
        "seed":20260903, "manifest_sha256":provenance["manifest_sha256"], "comparison":comparison,
        "source_only_selection":candidate["selection"], "independent_epochs_verified":len(history),
        "optimizer_updates":int(history.optimizer_updates.sum()), "amp_skips":int(history.amp_skips.sum()),
        "restored_payloads":sum(r["restored_payloads"] for r in records), "cloud_states":cloud,
        "preprocessing_audit":preflight["preprocessing_audit"], "holdout_evaluated":False,
        "target_used_for_selection":False, "target_used_for_training":False, "radiographs_uploaded":False,
        "automatic_full_cv":False}
    output = batch/"verification.json"
    if output.exists(): raise ValueError("Preserve completed verification")
    write_json(output, proof)
    print(json.dumps({k:proof[k] for k in ["all_passed", "model_run_id", "restored_payloads", "independent_epochs_verified"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default=SPEC)
    main(parser.parse_args().spec)
