"""Detach one frozen 08E queue with durable logs and a process-identity receipt."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.backbone_study import atomic_json
from dental_age.provenance import git_state, utc_now
from dental_age.representation_cv import verify_cv


def identity(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
    return None if fields[0] == "Z" else fields[19]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/representation-cv.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Launch from committed project root")
    spec, _, _ = verify_cv(args.spec)
    batch = Path(spec["output"])
    batch.mkdir(parents=True, exist_ok=True)
    lock = (batch/"launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if any((batch/name).exists() for name in ["status.json", "launch.json", "aggregate"]):
        raise SystemExit("Existing 08E queue; inspect status rather than launch another")
    child_environment = os.environ.copy()
    child_environment.update({key: "4" for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]})
    with (batch/"controller.log").open("a") as output:
        child = subprocess.Popen([sys.executable, "-u", "scripts/run_representation_cv.py", "--spec", args.spec],
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, env=child_environment,
            start_new_session=True, close_fds=True)
    receipt = {"launched_at": utc_now(), "controller_pid": child.pid, "controller_start_ticks": identity(child.pid),
        "spec": args.spec, "spec_name": spec["name"], "git": git_state(), "log": str(batch/"controller.log")}
    atomic_json(batch/"launch.json", receipt)
    time.sleep(1)
    if child.poll() is not None:
        raise SystemExit("Controller exited at startup; inspect persistent log")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
