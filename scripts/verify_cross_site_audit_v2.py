"""Additive verifier: accept audit result schema; preserve frozen v1 sources and bundles."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch
import yaml

from audit_cross_site_collapse import MODELS, SCOPE, verify_config
from dental_age.cross_site import METADATA, partitions, source_standardization
from dental_age.cross_site_audit import select_rows
from dental_age.provenance import file_hash, utc_now, write_json
from dental_age.provenance import git_state
from dental_age.tracking import configure_storage


def checked_numeric_restore(local, result, scope):
    """Check both copies directly; audit scope flags live in the immutable summary."""
    local = Path(local)
    restored = Path("artifacts/restored")/result["run_id"]
    proof = json.loads((restored/"RESTORE_VERIFICATION.json").read_text())
    sums = json.loads((local/"checksums.json").read_text())
    if (result["status"] != "complete" or result["scope"] != scope or not sums
            or file_hash(local/"checksums.json") != result["checksums_sha256"]
            or not proof["all_sha256_match"] or proof["scope"] != scope
            or proof["artifact"] != result["artifact"] or proof["verified_files"] != len(sums)
            or json.loads((restored/"checksums.json").read_text()) != sums):
        raise ValueError("Audit restore identity differs")
    for directory in [local, restored]:
        for name, digest in sums.items():
            path = (directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or file_hash(path) != digest:
                raise ValueError("Audit payload checksum differs")
        summary = json.loads((directory/"summary.json").read_text())
        if summary["scope"] != scope or summary["holdout_evaluated"] or summary["new_optimizer_updates"] != 0:
            raise ValueError("Read-only development audit scope violated")
    return result, {"restored_payloads": len(sums)}


def equal(actual, expected):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError("Diagnostic dictionary keys differ")
        for key in expected:
            equal(actual[key], expected[key])
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError("Diagnostic list lengths differ")
        for left, right in zip(actual, expected):
            equal(left, right)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if not np.isclose(actual, expected, rtol=1e-11, atol=1e-12):
            raise ValueError("Diagnostic number differs")
    elif actual != expected:
        raise ValueError("Diagnostic value differs")


def verify(spec):
    local = Path(spec["output"])
    result = json.loads((local/"result.json").read_text())
    _, restore = checked_numeric_restore(local, result, SCOPE)
    directory = Path("artifacts/restored")/result["run_id"]
    saved = lambda name: json.loads((directory/name).read_text())
    equal(saved("config.json"), spec)
    provenance, summary = saved("provenance.json"), saved("summary.json")
    commit = provenance["git"]["commit"]
    if provenance["git"]["dirty"] or provenance["seed"] != 20260903:
        raise ValueError("Audit did not start from clean single-seed sources")
    frozen_config = subprocess.run(["git", "show", commit+":configs/cross-site-collapse-audit.yaml"],
        check=True, capture_output=True, text=True).stdout
    equal(yaml.safe_load(frozen_config), spec)
    for path, digest in spec["source_sha256"].items():
        data = subprocess.run(["git", "show", commit+":"+path], check=True, capture_output=True).stdout
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Recorded Git source differs")
    manifest = Path("data/processed/legacy-v2/development.csv")
    if file_hash(manifest) != provenance["manifest_sha256"]:
        raise ValueError("Manifest changed")
    frame = pd.read_csv(manifest)
    selected = pd.read_csv(directory/"selected-rows.csv")
    pd.testing.assert_frame_equal(selected, select_rows(frame)[METADATA].reset_index(drop=True), check_dtype=False)
    cohort = partitions(frame, "iium_to_fkg")[1][METADATA]
    features = np.load(directory/"features.npz", allow_pickle=False)
    statistics = saved("feature-statistics.json")
    if set(features.files) != set(statistics):
        raise ValueError("Feature matrices differ")
    for key in features.files:
        matrix = features[key].astype(np.float64)
        if matrix.shape[0] != 12 or matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError("Invalid restored feature matrix")
        centered = matrix-matrix.mean(axis=0)
        sd = np.sqrt(np.mean(centered**2, axis=0))
        equal(statistics[key], {"shape": list(matrix.shape), "mean_coordinate_std": float(sd.mean()),
            "max_coordinate_std": float(sd.max()), "varying_coordinates_above_1e_minus6": int((sd > 1e-6).sum()),
            "rms": float(np.sqrt(np.mean(matrix*matrix)))})
    if len(features.files) != 8*(2*10+4):
        raise ValueError("Incomplete four-model/two-precision branch traces")
    for name in MODELS:
        for precision in ["amp", "fp32"]:
            prefix = name+"/"+precision+"/"
            global_features, local_features = features[prefix+"backbone/global"], features[prefix+"backbone/local"]
            fusion = np.concatenate([global_features, local_features, np.abs(global_features-local_features)], axis=1)
            # Rank-2 arrays retain the actual forward dtype, including FP16 subtraction.
            if not np.array_equal(fusion, features[prefix+"fused_input/fused"]):
                raise ValueError("Global/local fusion trace is inconsistent")
    predictions = pd.read_csv(directory/"predictions.csv")
    if len(predictions) != 6*270 or predictions.duplicated(["checkpoint", "precision", "sample_id"]).any():
        raise ValueError("Invalid replay count/duplicates")
    scores, differences, counters = {}, {}, {}
    for name, (direction, checkpoint) in list(MODELS.items())[1:]:
        parent = Path(spec["parents"][direction]["directory"])
        state = torch.load(parent/checkpoint, map_location="cpu")
        history = pd.read_csv(parent/"history.csv")
        rows = history.loc[history.epoch <= state["epoch"]]
        updates = int(rows.optimizer_updates.sum())
        if set(int(v["step"]) for v in state["optimizer"]["state"].values()) != {updates}:
            raise ValueError("AdamW counters disagree with epoch history")
        stats = source_standardization(partitions(frame, direction)[0])
        for key in stats:
            if float(state["model"]["age_"+key]) != float(np.float32(stats[key])):
                raise ValueError("Wrong age standardization buffer")
        check = saved("optimizer-checks.json")[name]
        if check["checkpoint_sha256"] != file_hash(parent/checkpoint) or check["optimizer_updates"] != updates:
            raise ValueError("Checkpoint identity/counter differs")
        counters[name] = {"epoch": int(state["epoch"]), "optimizer_updates": updates,
                          "amp_skips": int(rows.amp_skips.sum()), "checkpoint_sha256": check["checkpoint_sha256"]}
        reference = pd.read_csv(parent/("target-predictions.csv" if direction == "fkg_to_iium" else
            "source-validation-predictions.csv" if checkpoint == "best.pt" else "source-epoch-predictions.csv"))
        if "epoch" in reference:
            reference = reference.loc[reference.epoch.eq(state["epoch"])]
        for precision in ["amp", "fp32"]:
            replay = predictions.loc[predictions.checkpoint.eq(name)&predictions.precision.eq(precision)]
            pd.testing.assert_frame_equal(replay[METADATA].reset_index(drop=True), cohort.reset_index(drop=True), check_dtype=False)
            values = replay.prediction.to_numpy(dtype=np.float64)
            scores[name+"/"+precision] = {"n": len(values), "mae": float(np.mean(np.abs(values-replay.age_years))),
                "prediction_std": float(np.std(values)), "min": float(np.min(values)), "max": float(np.max(values))}
            if precision == "amp":
                expected = replay[["sample_id"]].merge(reference[["sample_id", "prediction"]], on="sample_id", validate="one_to_one")
                if not np.allclose(values, expected.prediction, rtol=0, atol=1e-6):
                    raise ValueError("Restored AMP replay changed")
        pivot = predictions.loc[predictions.checkpoint.eq(name)].pivot(index="sample_id", columns="precision", values="prediction")
        delta = np.abs(pivot.amp-pivot.fp32)
        differences[name] = {"max_abs_amp_vs_fp32": float(delta.max()), "mean_abs_amp_vs_fp32": float(delta.mean())}
        del state
    equal(scores, summary["scores"])
    equal(differences, summary["precision_differences"])
    if any(not value["unchanged"] or value["before_sha256"] != value["after_sha256"]
           for value in summary["state_immutability"].values()) or set(summary["state_immutability"]) != set(MODELS):
        raise ValueError("Checkpoint state mutation")
    if summary["new_optimizer_updates"] != 0 or summary["holdout_evaluated"] or summary["radiographs_uploaded"]:
        raise ValueError("Audit scope violated")
    configure_storage()
    import wandb
    api = wandb.Api(api_key=Path(".secrets/wandb-api-key").read_text().strip(), timeout=30)
    cloud = api.run("orieabyanm-brawijaya-university/orie-dental-age-estimation/"+result["run_id"])
    if cloud.state != "finished":
        raise ValueError("Cloud run is not finished")
    proof = {"all_passed": True, "verified_at": utc_now(), "scope": SCOPE, "run_id": result["run_id"],
        "wandb_url": result["wandb_url"], "artifact": result["artifact"], "clean_source_commit": commit,
        "seed": 20260903, "manifest_sha256": provenance["manifest_sha256"], "restored_payloads": restore["restored_payloads"],
        "cloud_state": cloud.state, "scores": scores, "precision_differences": differences,
        "checkpoint_counters": counters, "feature_statistics": statistics, "gradients": saved("gradients.json"),
        "state_immutability": summary["state_immutability"], "trace_rows": 12, "trace_matrices": len(features.files),
        "replay_predictions": len(predictions), "new_optimizer_updates": 0, "holdout_evaluated": False,
        "radiographs_uploaded": False, "source_sha256": spec["source_sha256"],
        "verifier": {"path": "scripts/verify_cross_site_audit_v2.py", "sha256": file_hash(__file__),
            "git": git_state(), "reason": "Audit result scope flags are in immutable summary, not legacy result schema; v1 sources preserved"}}
    write_json(local/"verification.json", proof)
    print(json.dumps({key: proof[key] for key in ["all_passed", "run_id", "restored_payloads", "trace_matrices", "replay_predictions"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cross-site-collapse-audit.yaml")
    args = parser.parse_args()
    verify(verify_config(args.config))
