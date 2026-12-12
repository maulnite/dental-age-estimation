"""Detach exactly two frozen continuation arms; retain immutable process receipts."""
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
from dental_age.tail_specialization import verify_spec

if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]: raise SystemExit("Launch committed sources from project root")
spec, _ = verify_spec("configs/tail-screen.yaml")
receipt = Path("artifacts/tail-screen-launch.json")
lock = Path("artifacts/tail-screen-launch.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
if receipt.exists() or Path(spec["output"]).exists(): raise SystemExit("Existing tail queue: inspect rather than relaunch")
env = os.environ.copy()
env.update({k: "4" for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]})
log = Path("artifacts/tail-screen-controller.log")
with log.open("a") as output:
    child = subprocess.Popen([sys.executable, "-u", "scripts/run_tail_screen.py"], stdout=output, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, env=env, start_new_session=True, close_fds=True)
fields = Path(f"/proc/{child.pid}/stat").read_text().split(") ", 1)[1].split()
data = {"launched_at": utc_now(), "pid": child.pid, "start_ticks": fields[19], "git": git_state(), "log": str(log),
    "spec": "configs/tail-screen.yaml", "output": spec["output"], "new_training_jobs": 2}
atomic_json(receipt, data)
time.sleep(1)
if child.poll() is not None: raise SystemExit("Controller exited; inspect durable log")
print(json.dumps(data, indent=2))
