"""Detach one frozen CPU-only 08F study; preserve any existing outputs."""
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
from dental_age.dual_fusion import verify_spec
from dental_age.provenance import git_state, utc_now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="configs/stage08f-fusion.yaml")
    args = parser.parse_args()
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]:
        raise SystemExit("Launch committed sources from the project root")
    spec, _ = verify_spec(args.spec)
    directory = Path("artifacts")
    lock = (directory/"stage08f-launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = directory/"stage08f-launch.json"
    if receipt.exists() or Path(spec["output"]).exists():
        raise SystemExit("08F launch/output already exists; inspect rather than overwrite")
    child_env = os.environ.copy()
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env.update({k: "4" for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]})
    log = directory/"stage08f-controller.log"
    with log.open("a") as output:
        child = subprocess.Popen([sys.executable, "-u", "scripts/run_dual_fusion.py", "--spec", args.spec],
            stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=child_env,
            start_new_session=True, close_fds=True)
    fields = Path(f"/proc/{child.pid}/stat").read_text().split(") ", 1)[1].split()
    data = {"launched_at": utc_now(), "pid": child.pid, "start_ticks": fields[19], "git": git_state(),
        "spec": args.spec, "log": str(log), "output": spec["output"], "gpu_training": False}
    atomic_json(receipt, data)
    time.sleep(1)
    if child.poll() is not None:
        raise SystemExit("08F exited during startup; inspect durable log")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
