"""Saved-checkpoint source-collapse audit, with numeric-only W&B backup."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch

from audit_dinov3_collapse import compare_states, gradient_audit
from dental_age.backbones import StandardizedHuber
from dental_age.cross_site import METADATA, partitions, source_standardization, verify_spec as verify_parent
from dental_age.cross_site_audit import dual_trace, feature_stats, optimizer_check, prediction_stats, select_rows
from dental_age.cross_site_training import initialize, loader, state_digest
from dental_age.data import load_config, load_development
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.representation import RepresentationDataset
from dental_age.three_model_ensemble import checked_restore
from dental_age.tracking import log_files, start_run
from dental_age.training import predict, seed_everything

SCOPE = "cross-site-saved-checkpoint-technical-audit"
MODELS = {"initial_iium": ("iium_to_fkg", None), "iium_best": ("iium_to_fkg", "best.pt"),
          "iium_last": ("iium_to_fkg", "last.pt"), "fkg_best": ("fkg_to_iium", "best.pt")}
PAYLOADS = ["config.json", "provenance.json", "selected-rows.csv", "predictions.csv", "features.npz",
            "feature-statistics.json", "parameter-drift.json", "optimizer-checks.json", "gradients.json", "summary.json"]


def verify_config(path):
    spec = load_config(path)
    expected = {"scope": SCOPE, "seed": 20260903, "cpu_threads": 4, "gpu_memory_fraction": .2,
                "minimum_free_gpu_mib": 12288, "trace_rows": 12, "trace_batch_size": 2,
                "gradient_rows": 2, "replay_rows": 270, "replay_batch_size": 16,
                "max_optimizer_updates": 0, "holdout_evaluated": False, "additional_training_seeds": False}
    if any(spec[key] != value for key, value in expected.items()) or spec["models"] != list(MODELS):
        raise ValueError("Only the bounded read-only audit is permitted")
    for key in ["parent_config", "parent_verification"]:
        if file_hash(spec[key]) != spec[key+"_sha256"]:
            raise ValueError("Frozen parent changed")
    if not json.loads(Path(spec["parent_verification"]).read_text())["all_passed"]:
        raise ValueError("Unverified parent")
    verify_parent(spec["parent_config"])
    for path, digest in spec["source_sha256"].items():
        if file_hash(path) != digest:
            raise ValueError("Frozen audit source changed: "+path)
    output = Path(spec["output"]).resolve()
    if not output.is_relative_to(Path("runs").resolve()):
        raise ValueError("Output must stay in project runs")
    for pin in spec["parents"].values():
        checked_restore(pin["directory"], pin, "source-only-cross-site-fold0")
    return spec


def run_audit(spec):
    if git_state()["dirty"]:
        raise ValueError("Commit audit sources before execution")
    directory = Path(spec["output"])
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(spec["cpu_threads"])
    seed_everything(spec["seed"], True)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(spec["gpu_memory_fraction"], device)
    if torch.cuda.mem_get_info()[0] < spec["minimum_free_gpu_mib"]*1024**2:
        raise RuntimeError("Wait for at least 12 GiB free GPU memory")
    provenance = {"created_at": utc_now(), "scope": SCOPE, "git": git_state(), "environment": environment(),
                  "seed": spec["seed"], "source_sha256": spec["source_sha256"]}
    write_json(directory/"config.json", spec)
    frame, root, data = load_development("data/processed/legacy-v2")
    provenance["manifest_sha256"] = data["files"]["development.csv"]
    selected = select_rows(frame)
    selected[METADATA].to_csv(directory/"selected-rows.csv", index=False)
    validation = partitions(frame, "iium_to_fkg")[1]
    dataset = RepresentationDataset(selected, root, "dualview_320", False)
    items = [dataset[i] for i in range(len(dataset))]
    images = torch.stack([item["image"] for item in items]).to(device)
    targets = torch.tensor(selected.age_years.to_numpy(), dtype=torch.float32, device=device)
    features, checks, drift, gradients, immutable, predictions = {}, {}, {}, {}, {}, []
    with start_run(spec, directory, "technical-audit", spec["name"]) as run:
        write_json(directory/"wandb-run.json", {"id": run.id, "url": run.url})
        for pin in spec["parents"].values():
            run.use_artifact(pin["artifact"])
        for name, (direction, checkpoint) in MODELS.items():
            print(json.dumps({"audit_model": name, "phase": "starting"}), flush=True)
            parent = Path(spec["parents"][direction]["directory"])
            config = json.loads((parent/"config.json").read_text())
            train, _, _ = partitions(frame, direction)
            seed_everything(spec["seed"], True)
            model, stats, fingerprint = initialize(config, train, device)
            prior = json.loads((parent/"provenance.json").read_text())
            if fingerprint != prior["initialization_backbone_sha256"] or stats != prior["target_standardization"]:
                raise ValueError("Initialization or source statistics changed")
            initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if checkpoint:
                state = torch.load(parent/checkpoint, map_location="cpu")
                model.load_state_dict(state["model"], strict=True)
                checks[name] = {**optimizer_check(state, pd.read_csv(parent/"history.csv"),
                    json.loads((parent/"optimizer-specification.json").read_text()), stats),
                    "checkpoint_sha256": file_hash(parent/checkpoint), "initial_backbone_sha256": fingerprint}
                drift[name] = compare_states(initial, state["model"], dict(model.named_parameters()))
                del state
            before = state_digest(model.state_dict())
            # Small, deterministic smoke forward before full physical-batch replay.
            model.eval()
            with torch.no_grad():
                if not torch.isfinite(model(images[:2])).all():
                    raise ValueError("Nonfinite smoke output")
            for precision in ["amp", "fp32"]:
                for layer, array in dual_trace(model, images, spec["trace_batch_size"], precision == "amp").items():
                    features[name+"/"+precision+"/"+layer] = array
                if checkpoint:
                    values = predict(model, loader(config, validation, root), device, precision == "amp")
                    result = validation[METADATA].merge(values, on="sample_id", validate="one_to_one")
                    if len(result) != spec["replay_rows"]:
                        raise ValueError("Incomplete replay")
                    if precision == "amp":
                        reference = pd.read_csv(parent/("target-predictions.csv" if direction == "fkg_to_iium"
                            else "source-validation-predictions.csv" if checkpoint == "best.pt" else "source-epoch-predictions.csv"))
                        if "epoch" in reference:
                            reference = reference.loc[reference.epoch == checks[name]["epoch"]]
                        expected = result[["sample_id"]].merge(reference[["sample_id", "prediction"]],
                            on="sample_id", validate="one_to_one").prediction.to_numpy()
                        difference = float(np.abs(result.prediction.to_numpy()-expected).max())
                        if difference > 1e-6:
                            raise ValueError("AMP replay differs from frozen predictions")
                        checks[name]["amp_replay_max_abs_difference"] = difference
                    result["checkpoint"], result["precision"] = name, precision
                    predictions.append(result)
                    print(json.dumps({"audit_model": name, "precision": precision, **prediction_stats(result)}), flush=True)
            gradients[name] = gradient_audit(model, images[:spec["gradient_rows"]], targets[:spec["gradient_rows"]],
                StandardizedHuber(stats["std"], 5.))
            after = state_digest(model.state_dict())
            if before != after:
                raise ValueError("Read-only audit changed model state")
            immutable[name] = {"before_sha256": before, "after_sha256": after, "unchanged": True}
            del model, initial
            gc.collect()
            torch.cuda.empty_cache()
        output = pd.concat(predictions, ignore_index=True)
        output.to_csv(directory/"predictions.csv", index=False)
        np.savez_compressed(directory/"features.npz", **features)
        feature_statistics = {key: feature_stats(value) for key, value in features.items()}
        scores = {name+"/"+precision: prediction_stats(rows) for (name, precision), rows in output.groupby(["checkpoint", "precision"])}
        differences = {}
        for name in list(MODELS)[1:]:
            rows = output.loc[output.checkpoint.eq(name)].pivot(index="sample_id", columns="precision", values="prediction")
            differences[name] = {"max_abs_amp_vs_fp32": float(np.abs(rows.amp-rows.fp32).max()),
                                 "mean_abs_amp_vs_fp32": float(np.abs(rows.amp-rows.fp32).mean())}
        summary = {"scope": SCOPE, "seed": spec["seed"], "scores": scores, "precision_differences": differences,
            "state_immutability": immutable, "trace_rows": len(selected), "replay_rows": len(validation),
            "new_optimizer_updates": 0, "holdout_evaluated": False, "radiographs_uploaded": False,
            "selected_age_bin_counts": {str(k): int(v) for k,v in selected.age_bin.value_counts().sort_index().items()},
            "feature_reduction": "spatial channel mean; separate global/local branches; per-image variation",
            "seconds": time.monotonic()-started}
        for filename, value in [("provenance.json", provenance), ("summary.json", summary),
                ("optimizer-checks.json", checks), ("parameter-drift.json", drift),
                ("gradients.json", gradients), ("feature-statistics.json", feature_statistics)]:
            write_json(directory/filename, value)
        write_json(directory/"checksums.json", {name: file_hash(directory/name) for name in PAYLOADS})
        artifact = log_files(run, spec["name"], "cross-validation", [directory/name for name in [*PAYLOADS, "checksums.json"]],
            metadata={"scope": SCOPE, "radiographs_uploaded": False, "new_optimizer_updates": 0})
        artifact.wait()
        run.summary.update({"new_optimizer_updates": 0, "replay_predictions": len(output), "trace_matrices": len(features),
            **{key.replace("/", "_")+"_prediction_std": value["prediction_std"] for key, value in scores.items()}})
        result = {"status": "complete", "scope": SCOPE, "run_id": run.id, "wandb_url": run.url,
                  "artifact": artifact.qualified_name, "checksums_sha256": file_hash(directory/"checksums.json")}
        write_json(directory/"result.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cross-site-collapse-audit.yaml")
    args = parser.parse_args()
    run_audit(verify_config(args.config))
