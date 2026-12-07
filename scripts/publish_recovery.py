"""Back up recovered numeric outputs and model weights; never upload radiographs."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.data import load_config
from dental_age.provenance import file_hash,git_state,write_json
from dental_age.tracking import start_run


def verify_sources(root,report):
    root=Path(root).resolve()
    expected=dict(report["recovered_oof_files"])
    expected.update({item["path"]:item["sha256"] for item in report["checkpoint_files"]})
    for name,digest in expected.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_hash(path)!=digest:
            raise ValueError(f"Recovered source changed after verification: {Path(name).name}")
    return len(expected)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",default="artifacts/recovered-kaggle")
    parser.add_argument("--config",default="configs/baseline.yaml")
    args=parser.parse_args()
    root=Path(args.root)
    report_path=root/"verification.json"
    report=json.loads(report_path.read_text())
    if not report["all_membership_checks_passed"] or any(report["checks"].values()):
        raise SystemExit("Historical membership verification must pass first.")
    verify_sources(root,report)
    config=load_config(args.config)
    config={"tracking":{**config["tracking"],"group":"server-historical-recovery"},
            "scope":"historical-recovery-not-retraining","git":git_state(),
            "verification_sha256":file_hash(report_path),"source_kernels":report["sources"]}
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory=Path("runs")/f"historical-recovery-{stamp}"
    files={"verification.json":report_path}
    for stage in ["07b","08e","08g1"]:
        for path in sorted((root/stage).rglob("*")):
            if path.is_file() and path.suffix in {".csv",".json",".pt",".pth"} and "wandb" not in path.parts:
                if path.suffix in {".csv",".json"} and re.search(r"wandb_v1_[A-Za-z0-9_-]+|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}",path.read_text(errors="ignore")):
                    raise SystemExit("Credential-like value detected; refusing publication.")
                files[str(path.relative_to(root))]=path
    for name in ["07b-5fold-backbone-pretraining-confirmation.ipynb",
                 "08e-5fold-dualview-fixed-ageaware-moe-wandb.ipynb",
                 "08g1-staged-tail-specialization-guardrails-gradcam.ipynb"]:
        files[f"source/{name}"]=Path("notebooks/archive")/name
    if not any(p.suffix==".pt" for p in files.values()):
        raise SystemExit("Historical checkpoints missing; download them before publication.")
    with start_run(config,directory,"historical-recovery","server-historical-artifact-recovery") as run:
        import wandb
        for label,metrics in report["metrics_07b"].items():
            run.summary[f"historical07b/{label}/mae"]=metrics["mae"]
        for label,metrics in report["metrics_08e"].items():
            run.summary[f"historical08e/{label}/mae"]=metrics["mae"]
        run.summary.update({"verified_development_samples":report["shared_samples"],
                            "fold_mismatches":report["checks"]["fold_mismatches"],
                            "historical_checkpoint_files":len(report["checkpoint_files"]),
                            "server_retraining":False})
        write_json(directory/"checksums.json",{name:file_hash(path) for name,path in files.items()})
        artifact=wandb.Artifact("historical-kaggle-recovery-20261207",type="historical-model",
                    metadata={"scope":"historical-recovery", "source_kernels":report["sources"],
                              "server_manifest_sha256":report["server_manifest_sha256"]})
        for name,path in files.items():
            artifact.add_file(str(path),name=name)
        artifact.add_file(str(directory/"checksums.json"),name="checksums.json")
        artifact=run.log_artifact(artifact)
        artifact.wait()
        result={"run_id":run.id,"run_url":run.url,"artifact":artifact.qualified_name,
                "file_count":len(files),"checkpoint_files":len(report["checkpoint_files"])}
        write_json(root/"wandb-recovery.json",result)
        write_json(directory/"result.json",result)
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
