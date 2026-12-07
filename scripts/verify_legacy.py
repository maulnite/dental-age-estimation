"""Verify recovered historical OOF files against the server's frozen folds."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.metrics import age_bins, regression_metrics
from dental_age.provenance import file_hash, utc_now, write_json


def historical_metrics(frame, prediction):
    metrics = regression_metrics(frame.age_years,frame[prediction])
    metrics["tail_45plus_macro_mae"] = metrics.pop("adult_tail_macro_mae")
    grouped = pd.DataFrame({"bin":age_bins(frame.age_years),
                            "ae":np.abs(frame[prediction]-frame.age_years)})
    per_bin = grouped.groupby("bin",observed=True).ae.mean()
    tail = per_bin.loc[per_bin.index.isin(["30–45","45–60","60+"])]
    metrics["legacy_adult_tail_macro_mae_30plus"] = float(tail.mean())
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",default="artifacts/recovered-kaggle")
    parser.add_argument("--prepared",default="data/processed/legacy-v2")
    parser.add_argument("--output",default="artifacts/recovered-kaggle/verification.json")
    args = parser.parse_args()
    root, prepared, output = Path(args.root),Path(args.prepared),Path(args.output)
    if output.exists():
        raise SystemExit("Verification output already exists; choose a new --output.")
    old_path = next((root/"07b").rglob("all_oof_predictions.csv"))
    dual_path = next((root/"08e").rglob("08e_combined_global_dual_oof.csv"))
    old, dual = pd.read_csv(old_path),pd.read_csv(dual_path)
    dev = pd.read_csv(prepared/"development.csv")
    if old.duplicated(["sample_id","model"]).any():
        raise ValueError("Duplicated historical sample/model rows")
    if old.groupby("sample_id")[["fold","source","age_years","group_id"]].nunique().ne(1).any().any():
        raise ValueError("Historical model outputs disagree on fold or metadata")
    folds = old[["sample_id","source","age_years","group_id","fold"]].drop_duplicates("sample_id")
    merged = dev.merge(folds,on="sample_id",how="outer",suffixes=("_server","_historical"),indicator=True,validate="one_to_one")
    common = merged.loc[merged._merge=="both"]
    checks = {
        "server_only":int((merged._merge=="left_only").sum()),
        "historical_only":int((merged._merge=="right_only").sum()),
        "fold_mismatches":int((common.cv_fold!=common.fold).sum()),
        "source_mismatches":int((common.source_server!=common.source_historical).sum()),
        "age_mismatches":int((~np.isclose(common.age_years_server,common.age_years_historical,atol=1e-9,rtol=0)).sum()),
        "group_id_mismatches":int((common.group_id_server!=common.group_id_historical).sum()),
    }
    comparison = folds.merge(dual[["sample_id","fold"]],on="sample_id",how="outer",indicator=True,validate="one_to_one",suffixes=("_07b","_08e"))
    checks["07b_08e_membership_mismatches"] = int((comparison._merge!="both").sum())
    checks["07b_08e_fold_mismatches"] = int((comparison.fold_07b!=comparison.fold_08e).sum())
    if len(common)!=1727 or any(checks.values()):
        raise ValueError(f"Historical split not identical: {checks}")
    metrics_07b={str(k):historical_metrics(g,"prediction") for k,g in old.groupby("model")}
    metrics_08e={k:historical_metrics(dual,k) for k in ["global_50_prediction","dualview_prediction","equal_global_dual","fixed_ageaware_moe"]}
    files=[old_path,dual_path]
    checkpoint_files=sorted((root/"08g1").rglob("*.pt"))
    report={
        "created_at":utc_now(),"scope":"historical artifact recovery; not server model retraining",
        "sources":{
            "07b":"https://www.kaggle.com/code/orieabyanmaulana/07b-5fold-backbone-pretraining-confirmation",
            "08e":"https://www.kaggle.com/code/orieabyanmaulana/08e-5fold-dualview-fixed-ageaware-moe-wandb",
            "08g1":"https://www.kaggle.com/code/orieabyanmaulana/08g1-staged-tail-specialization-guardrails-gradcam",
        },
        "download_version":"latest output retrieved; exact bytes identified by SHA-256",
        "server_manifest_sha256":file_hash(prepared/"development.csv"),
        "historical_unique_samples":len(folds),"server_unique_samples":len(dev),
        "shared_samples":len(common),"checks":checks,"all_membership_checks_passed":True,
        "metrics_07b":metrics_07b,"metrics_08e":metrics_08e,
        "recovered_oof_files":{str(p.relative_to(root)):file_hash(p) for p in files},
        "checkpoint_files":[{"path":str(p.relative_to(root)),"bytes":p.stat().st_size,"sha256":file_hash(p)} for p in checkpoint_files],
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,report)
    print(json.dumps({"shared_samples":len(common),"checks":checks,
                      "historical_equal_global_dual_mae":metrics_08e["equal_global_dual"]["mae"],
                      "checkpoint_files":len(checkpoint_files),"report":str(output)},indent=2))


if __name__=="__main__":
    main()
