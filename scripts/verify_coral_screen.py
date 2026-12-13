"""CPU reconstruction of CORAL source selection, label-free exposure and paired contrasts."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
os.environ["CUDA_VISIBLE_DEVICES"]=""
for key in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]: os.environ[key]="4"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
import torch
from verify_cross_site import (compare_metrics, independent_intervals, independent_metrics,
    independent_partition_audit, restore, same, source_proof, valid_frame)
from verify_iium_lr_repair import independent_pairs
from dental_age.cross_site import SCOPE, partitions
from dental_age.coral import SCOPE as UDA_SCOPE, UDA, COLUMNS
from dental_age.coral_screen import PREFLIGHT, SPEC, SUMMARY, resolved_config, scientific_changes, require_coral_change, verify_spec
from dental_age.provenance import file_hash, utc_now, write_json
from dental_age.tracking import configure_storage

def verify_model(directory, config, spec, frame, preflight):
    result, record = restore(directory, UDA_SCOPE)
    directory = Path(directory)
    saved = lambda name: json.loads((directory/name).read_text())
    assert saved("config.json") == config
    provenance = saved("provenance.json")
    source_proof(provenance, {"source_sha256": config["research"]["source_sha256"]})
    train, val, target = partitions(frame, "iium_to_fkg")
    audit = independent_partition_audit((train, val, target))
    assert audit == saved("split-audit.json")
    assert provenance["target_standardization"] == audit["source_training_standardization"]
    assert provenance["initialization_backbone_sha256"] == preflight["initialization_backbone_sha256"]
    assert provenance["initialization"] == "original_external_pretrained_weights"
    assert provenance["manifest_sha256"] == file_hash("data/processed/legacy-v2/development.csv")
    assert provenance["seed"] == 20260903 and provenance["validation_fold"] == 0
    history, epochs = pd.read_csv(directory/"history.csv"), pd.read_csv(directory/"source-epoch-predictions.csv")
    assert 1 <= len(history) <= 20 and history.epoch.tolist() == list(range(1, len(history)+1))
    assert len(epochs) == len(history)*len(val)
    best, best_epoch, bad = float("inf"), None, 0
    for row in history.to_dict("records"):
        assert bad < 5
        epoch = int(row["epoch"])
        part = epochs.loc[epochs.epoch == epoch]
        valid_frame(part, val)
        actual = independent_metrics(part.age_years.to_numpy(), part.prediction.to_numpy())
        compare_metrics(actual, {key: None if pd.isna(row[key]) else row[key] for key in actual if key != "composite"})
        if actual["mae"] < best-1e-4: best, best_epoch, bad = actual["mae"], epoch, 0
        else: bad += 1
        assert row["optimizer_updates"] > 0 and row["optimizer_updates"]+row["amp_skips"] == math.ceil(len(train)/16)
        assert np.isfinite(row["train_loss"]) and row["seconds"] > 0
        same(row["selection_score"], actual["mae"])
        same([row["backbone_lr"], row["head_lr"]], [1e-6+(lr-1e-6)*(1+np.cos(np.pi*epoch/20))/2
            for lr in [config["training"]["backbone_learning_rate"], config["training"]["learning_rate"]]])
    assert len(history) == 20 or bad == 5
    selection = saved("selection.json")
    assert selection == result["selection"] and selection["best_epoch"] == best_epoch
    assert selection["completed_epochs"] == len(history) and selection["bad_epochs"] == bad
    assert selection["criterion"] == "source_validation_mae" and not selection["target_scored_during_selection"]
    assert selection["best_sha256"] == file_hash(directory/"best.pt")
    same(selection["source_validation_mae"], best)
    predictions = {}
    metrics = saved("metrics.json")
    for role, reference, filename in [("source_validation", val, "source-validation-predictions.csv"),
            ("target", target, "target-predictions.csv")]:
        values = pd.read_csv(directory/filename)
        valid_frame(values, reference)
        predictions[role] = values
        compare_metrics(independent_metrics(reference.age_years.to_numpy(), values.prediction.to_numpy()), metrics[role]["model"])
        compare_metrics(independent_metrics(reference.age_years.to_numpy(), np.full(len(reference), audit["source_training_median"])), metrics[role]["source_median"])
        mask = reference.age_bin.isin(audit["common_observed_age_bins"]).to_numpy()
        compare_metrics(independent_metrics(reference.loc[mask,"age_years"].to_numpy(), values.loc[mask,"prediction"].to_numpy()), metrics["common_bin_support"][role])
    assert metrics["common_bin_support"]["age_bins"] == audit["common_observed_age_bins"]
    assert metrics == result["metrics"]
    same(predictions["source_validation"].prediction, epochs.loc[epochs.epoch == best_epoch,"prediction"])
    expected = independent_intervals(target, predictions["target"].prediction.to_numpy(), audit["source_training_median"])
    actual = pd.read_csv(directory/"paired-bootstrap.csv").to_dict("records")
    for left,right in zip(actual,expected):
        for key,value in right.items():
            if isinstance(value,(str,int,bool)): assert left[key] == value
            else: same(left[key],value)
    table = pd.read_csv(directory/"subgroups.csv")
    assert len(table) == val.age_bin.nunique()+target.age_bin.nunique()
    for row in table.itertuples():
        values = predictions[row.role]
        part = values.loc[values.age_bin.eq(row.age_bin)]
        errors = part.prediction.to_numpy()-part.age_years.to_numpy()
        assert row.n == len(part)
        same([row.model_mae,row.model_bias,row.source_median_mae],
             [np.abs(errors).mean(),errors.mean(),np.abs(part.age_years-audit["source_training_median"]).mean()])
    for name, epoch in [("best.pt", best_epoch),("last.pt",len(history))]:
        checkpoint = torch.load(directory/name,map_location="cpu")
        assert checkpoint["epoch"] == epoch and checkpoint["config"] == config and checkpoint["provenance"] == provenance
        assert {"optimizer","scheduler","scaler","rng_python","rng_numpy","rng_torch","rng_cuda"} <= checkpoint.keys()
        steps = int(history.loc[history.epoch <= epoch,"optimizer_updates"].sum())
        assert set(int(value["step"]) for value in checkpoint["optimizer"]["state"].values()) == {steps}
        assert checkpoint["scheduler"]["last_epoch"] == epoch
        assert all(torch.isfinite(value).all() for value in checkpoint["model"].values())
        for key,value in audit["source_training_standardization"].items():
            assert checkpoint["model"]["age_"+key].item() == float(np.float32(value))
        for group,lr in zip(checkpoint["optimizer"]["param_groups"],
                [config["training"]["backbone_learning_rate"],config["training"]["learning_rate"]]):
            assert group["initial_lr"] == lr and group["weight_decay"] == 1e-4
        del checkpoint
    replay = saved("checkpoint-replay.json")
    assert replay["all_passed"] and replay["serialized_target_prediction_bitwise_equal"]
    assert replay["target_scored_only_after_selection"] and replay["best_sha256_before_and_after_target_inference"] == selection["best_sha256"]
    assert datetime.fromisoformat(replay["target_inference_started_at"]) >= datetime.fromisoformat(selection["selected_at"])
    assert not result["target_used_for_selection"] and not result["holdout_evaluated"]
    return result,record,predictions,provenance,history


def verify_adaptation(directory,frame,history,provenance):
    directory=Path(directory)
    expected=frame.loc[frame.source.eq("fkg_ub") & frame.cv_fold.isin([1,2,3,4]),COLUMNS].reset_index(drop=True)
    actual=pd.read_csv(directory/"adaptation-manifest.csv")
    pd.testing.assert_frame_equal(actual,expected)
    assert len(actual)==308 and actual.group_id.nunique()==307
    audit=json.loads((directory/"adaptation-audit.json").read_text())
    import hashlib
    membership="\n".join("|".join(map(str,row)) for row in expected.itertuples(index=False,name=None))
    assert audit["membership_sha256"]==hashlib.sha256(membership.encode()).hexdigest()
    assert audit["columns"]==COLUMNS and not audit["target_labels_passed_to_training"]
    train,val,target=partitions(frame,"iium_to_fkg")
    for other in [train,val,target]: assert not set(actual.group_id)&set(other.group_id)
    result=json.loads((directory/"result.json").read_text())
    assert result["target_adaptation_images_used_for_training"] and not result["target_labels_used_for_training"]
    assert not result["target_evaluation_used_for_training"]
    assert provenance["uda"]==UDA and provenance["backbone_buffer_count"]==0
    assert provenance["target_adaptation_images_used_for_training"] and not provenance["target_labels_used_for_training"]
    assert not provenance["target_evaluation_used_for_training"]
    steps=pd.read_csv(directory/"coral-steps.csv")
    assert len(steps)==len(history)*math.ceil(len(train)/16)
    for row in history.itertuples():
        part=steps.loc[steps.epoch.eq(row.epoch)]
        assert part.step.tolist()==list(range(1,69))
        source_ids=[value for ids in part.source_ids for value in json.loads(ids)]
        target_ids=[value for ids in part.target_ids for value in json.loads(ids)]
        assert len(source_ids)==1074 and len(set(source_ids))==1074 and set(source_ids)==set(train.sample_id)
        assert len(target_ids)==540 and set(target_ids)==set(actual.sample_id)
        assert part.source_n.tolist()==[16]*67+[2] and part.target_n.tolist()==[8]*38+[4]+[8]*29
        assert part.target_cycle.tolist()==[0]*39+[1]*29
        assert row.target_exposures==540 and row.target_unique==308 and row.target_cycles==1
        assert int(part.optimizer_updated.sum())==row.optimizer_updates
        assert (part.optimizer_updated==(part.amp_scale_after>=part.amp_scale_before)).all()
        assert np.isfinite(part[["age_loss","coral_global","coral_local","coral_loss","total_loss"]]).all().all()
        assert np.allclose(part.coral_loss,(part.coral_global+part.coral_local)/2,rtol=2e-7,atol=1e-12)
        same(part.weighted_coral_loss,.1*part.coral_loss)
        assert np.allclose(part.total_loss,part.age_loss+part.weighted_coral_loss,rtol=2e-6,atol=2e-6)
        for key,attr in [("age_loss","train_age_loss"),("coral_loss","train_coral_loss"),
                ("coral_global","train_coral_global"),("coral_local","train_coral_local"),("total_loss","train_loss")]:
            same(float(np.average(part[key],weights=part.source_n)),getattr(row,attr))
    for name in ["best.pt","last.pt"]:
        checkpoint=torch.load(directory/name,map_location="cpu")
        state=checkpoint["uda_state"]
        assert state["exposures"]==540 and state["cycles"]==1 and set(state["unique_ids"])==set(actual.sample_id)
        assert all(isinstance(state[key],torch.Tensor) for key in ["cpu_rng","cuda_rng","loader_rng"])
        del checkpoint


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
    require_coral_change(control_config, config)
    candidate, record, predictions, provenance, history = verify_model(batch/"model", config, spec, frame, preflight)
    control, control_record = restore(spec["control"]["directory"], SCOPE, spec["control"])
    raw, raw_record = restore(spec["raw_reference"]["directory"], SCOPE, spec["raw_reference"])
    verify_adaptation(batch/"model",frame,history,provenance)
    summary, summary_record = restore(batch/"aggregate", SUMMARY)
    summary_provenance = json.loads((batch/"aggregate/provenance.json").read_text())
    source_proof(summary_provenance, spec)
    assert summary_provenance["spec_sha256"] == file_hash(path)
    assert json.loads((batch/"aggregate/config.json").read_text())["spec"] == spec
    comparison = json.loads((batch/"aggregate/comparison.json").read_text())
    assert comparison["scientific_changes"] == scientific_changes(control_config, config)
    assert comparison["metrics"] == {"control": control["metrics"], "candidate": candidate["metrics"], "raw_reference": raw["metrics"]}
    intervals = []
    for role, filename in [("source_validation", "source-validation-predictions.csv"), ("target", "target-predictions.csv")]:
        for reference, key, saved_result in [("style","control",control),("raw","raw_reference",raw)]:
            prior = pd.read_csv(Path(spec[key]["directory"])/filename)
            valid_frame(prior, predictions[role])
            compare_metrics(independent_metrics(prior.age_years.to_numpy(), prior.prediction.to_numpy()), saved_result["metrics"][role]["model"])
            rows = independent_pairs(predictions[role], predictions[role].prediction.to_numpy(), prior.prediction.to_numpy(), role)
            for row in rows:
                row["role"] = "primary" if reference == "style" and role == "target" and row["metric"] == "macro_mae" else "secondary"
                row["reference"] = reference
            intervals.extend(rows)
    assert len(comparison["paired_comparisons"]) == len(intervals) == 8
    for left, right in zip(comparison["paired_comparisons"], intervals):
        assert left.keys() == right.keys()
        for key, value in right.items():
            if isinstance(value, (str,int,bool)): assert left[key] == value
            else: same(left[key], value)
    configure_storage()
    import wandb
    api = wandb.Api(api_key=Path(".secrets/wandb-api-key").read_text().strip(), timeout=30)
    records = [preflight_record, control_record, raw_record, record, summary_record]
    cloud = {r["run_id"]:api.run("orieabyanm-brawijaya-university/orie-dental-age-estimation/"+r["run_id"]).state for r in records}
    assert all(state == "finished" for state in cloud.values())
    proof = {"all_passed": True, "verified_at": utc_now(), "scope": SUMMARY, "run_id": summary["run_id"],
        "wandb_url": summary["wandb_url"], "model_run_id": candidate["run_id"],
        "clean_source_commit": provenance["git"]["commit"], "source_sha256": provenance["source_sha256"],
        "seed":20260903, "manifest_sha256":provenance["manifest_sha256"], "comparison":comparison,
        "source_only_selection":candidate["selection"], "independent_epochs_verified":len(history),
        "optimizer_updates":int(history.optimizer_updates.sum()), "amp_skips":int(history.amp_skips.sum()),
        "restored_payloads":sum(r["restored_payloads"] for r in records), "cloud_states":cloud,
        "adaptation_audit":preflight["adaptation_audit"], "holdout_evaluated":False,
        "target_used_for_selection":False, "target_adaptation_images_used_for_training":True,"target_labels_used_for_training":False,
        "target_evaluation_used_for_training":False, "radiographs_uploaded":False,
        "automatic_full_cv":False}
    output = batch/"verification.json"
    if output.exists(): raise ValueError("Preserve completed verification")
    write_json(output, proof)
    print(json.dumps({k:proof[k] for k in ["all_passed", "model_run_id", "restored_payloads", "independent_epochs_verified"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default=SPEC)
    main(parser.parse_args().spec)
