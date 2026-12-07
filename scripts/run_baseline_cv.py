"""Finish the frozen five-fold baseline sequentially, then publish verified OOF."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.cross_validation import aggregate_folds, publish_aggregate, validate_fold, verify_protocol
from dental_age.data import load_config, load_development
from dental_age.provenance import file_hash, utc_now, write_json


def alive(pid):
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().split(") ", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", default="configs/baseline-cv.yaml")
    parser.add_argument("--reuse", action="append", default=[], metavar="FOLD=DIRECTORY")
    parser.add_argument("--execution-plan", help="Explicit audited preprocessing-cache execution amendment")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root:
        raise SystemExit("Run from the repository root to keep all work in this workspace.")
    plan = load_config(args.study)
    execution = load_config(args.execution_plan) if args.execution_plan else None
    config = verify_protocol(plan, execution)
    batch = Path(plan["output"])
    batch.mkdir(parents=True, exist_ok=True)
    lock = (batch / "controller.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A controller already owns this study; refusing concurrent training.") from None
    if (batch / "aggregate/result.json").exists():
        raise SystemExit("This study already has a published aggregate. See its result.json.")
    frozen = batch / "protocol.json"
    if frozen.exists():
        stored = json.loads(frozen.read_text())
        # JSON object keys are strings, including YAML's integer reuse-fold keys.
        canonical_plan = json.loads(json.dumps(plan))
        if stored["protocol"] != canonical_plan or stored["protocol_sha256"] != file_hash(args.study):
            raise SystemExit("Study protocol changed after launch.")
    else:
        write_json(frozen, {"created_at": utc_now(), "protocol": plan, "protocol_sha256": file_hash(args.study)})
    if execution:
        amendment = batch / "execution-amendment.json"
        record = {"created_at": utc_now(), "specification": execution, "sha256": file_hash(args.execution_plan)}
        if amendment.exists():
            if json.loads(amendment.read_text())["sha256"] != record["sha256"]:
                raise SystemExit("Execution amendment changed after launch")
        else:
            write_json(amendment, record)
    manifest, _, _ = load_development(config["data"]["prepared_dir"])
    directories = {int(k): str(v) for k, v in plan["reuse_completed"].items()}
    for item in args.reuse:
        key, value = item.split("=", 1)
        if int(key) not in plan["folds"]:
            raise SystemExit("Reuse fold is outside this study")
        directories[int(key)] = value
    state = {"study": plan["name"], "controller_pid": os.getpid(), "started_at": utc_now(),
             "status": "running", "folds": {str(fold): {"status": "queued"} for fold in plan["folds"]}}

    def update():
        state["updated_at"] = utc_now()
        temporary = batch / "status.json.tmp"
        write_json(temporary, state)
        temporary.replace(batch / "status.json")

    def wait_clean_git():
        while subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
            state["status"] = "waiting-for-clean-git"
            update()
            time.sleep(5)
        state["status"] = "running"

    try:
        for fold in plan["folds"]:
            marker = batch / "fold1-complete.json"
            # Fold 1 was launched immediately after freezing the protocol.
            if fold == 1 and fold not in directories and (batch / "fold1-launch.json").exists():
                launch = json.loads((batch / "fold1-launch.json").read_text())
                state["folds"][str(fold)] = {"status": "running", **launch}
                update()
                while not marker.exists():
                    if not alive(launch["pid"]):
                        raise RuntimeError("Initial fold 1 stopped without a completion marker; inspect logs/fold1.log")
                    time.sleep(5)
                directories[fold] = json.loads(marker.read_text())["directory"]
            if fold not in directories:
                # An existing scientific run must be reviewed/reused explicitly.
                candidates = list(Path("runs").glob(f"*-{config['name']}-f{fold}-*"))
                if candidates:
                    raise RuntimeError(f"Existing fold {fold} outputs found. Verify them and pass --reuse {fold}=DIRECTORY.")
                wait_clean_git()
                verify_protocol(plan, execution)
                (batch / "logs").mkdir(exist_ok=True)
                with (batch / f"logs/fold{fold}.log").open("x") as output:
                    command = [sys.executable, "-u", "-m", "dental_age.cli", "train",
                               "--config", plan["baseline_config"], "--fold", str(fold)]
                    if execution and fold in execution["folds"]:
                        command.extend(["--pixel-cache-audit", execution["pixel_cache"]["audit"],
                                        "--pixel-cache-audit-sha256", execution["pixel_cache"]["audit_sha256"]])
                        if execution["pixel_cache"].get("artifact"):
                            command.extend(["--pixel-cache-artifact", execution["pixel_cache"]["artifact"]])
                    child = subprocess.Popen(command,
                                stdout=output, stderr=subprocess.STDOUT, cwd=root)
                    state["folds"][str(fold)] = {"status": "running", "pid": child.pid, "started_at": utc_now()}
                    update()
                    code = child.wait()
                if code:
                    raise RuntimeError(f"Fold {fold} exited with status {code}; inspect logs/fold{fold}.log")
                candidates = list(Path("runs").glob(f"*-{config['name']}-f{fold}-*"))
                if len(candidates) != 1:
                    raise RuntimeError(f"Expected exactly one new scientific run for fold {fold}")
                directories[fold] = str(candidates[0])
            record, _ = validate_fold(directories[fold], fold, config, manifest, plan, execution)
            state["folds"][str(fold)] = {"status": "complete", **record}
            update()
            print(json.dumps({"fold": fold, "mae": record["metrics"]["mae"], "directory": record["directory"]}), flush=True)
        wait_clean_git()
        state["status"] = "aggregating"
        update()
        output = aggregate_folds(plan, directories, manifest, execution)
        result = publish_aggregate(plan, output, execution)
        state.update(status="complete", aggregate=str(output), result=result)
        update()
        print(json.dumps(result), flush=True)
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error))
        update()
        raise


if __name__ == "__main__":
    main()
