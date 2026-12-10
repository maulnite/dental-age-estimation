"""Detach the study with file-backed logs and a durable process identity receipt."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.backbone_study import atomic_json
from dental_age.convnext_lr import verify_followup
from dental_age.provenance import git_state, utc_now


def identity(pid):
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().split(") ", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/convnext-lr-followup.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Launch from the repository root with committed source/configs")
    study, _ = verify_followup(args.spec)
    batch = Path(study["output"])
    batch.mkdir(parents=True, exist_ok=True)
    lock = (batch / "launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ("status.json", "launch.json"):
        if (batch / name).exists():
            previous = json.loads((batch / name).read_text())
            pid = previous.get("controller_pid")
            tick = previous.get("controller_start_ticks")
            if pid and tick and identity(pid) == tick:
                raise SystemExit("This study is already running; use status_convnext_lr.py")
    if (batch / "aggregate").exists():
        raise SystemExit("Study already completed")
    environment = os.environ.copy()
    environment.update({key: "4" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    environment["PYTHONUNBUFFERED"] = "1"
    with (batch / "controller.log").open("a") as output:
        child = subprocess.Popen([sys.executable, "-u", "scripts/run_convnext_lr.py", "--spec", args.spec],
                                 stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True, env=environment)
    receipt = {"launched_at": utc_now(), "controller_pid": child.pid,
               "controller_start_ticks": identity(child.pid), "study": study["name"],
               "study_config": args.spec, "log": str(batch / "controller.log"), "git": git_state()}
    atomic_json(batch / "launch.json", receipt)
    time.sleep(1)
    if child.poll() is not None:
        raise SystemExit("Controller exited at startup; inspect its persistent controller.log")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
