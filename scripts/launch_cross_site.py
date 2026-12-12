"""Detach only the two registered source-only directions; do not relaunch over output."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dental_age.backbone_study import atomic_json
from dental_age.cross_site import verify_spec
from dental_age.provenance import git_state, utc_now

if Path.cwd().resolve() != Path(__file__).resolve().parents[1] or git_state()["dirty"]: raise SystemExit("Launch committed sources from project root")
spec, _ = verify_spec("configs/cross-site-screen.yaml")
lock = Path("artifacts/cross-site-launch.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
receipt = Path("artifacts/cross-site-launch.json")
if receipt.exists() or Path(spec["output"]).exists(): raise SystemExit("Existing cross-site queue: inspect instead of relaunch")
env = os.environ.copy()
env.update({k: "4" for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]})
log_path = Path("artifacts/cross-site-controller.log")
with log_path.open("a") as log:
    child = subprocess.Popen([sys.executable, "-u", "scripts/run_cross_site.py"], stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True, close_fds=True)
fields = Path(f"/proc/{child.pid}/stat").read_text().split(") ", 1)[1].split()
record = {"launched_at": utc_now(), "pid": child.pid, "start_ticks": fields[19], "git": git_state(),
    "spec": "configs/cross-site-screen.yaml", "output": spec["output"], "log": str(log_path), "new_training_jobs": 2}
atomic_json(receipt, record)
time.sleep(1)
if child.poll() is not None: raise SystemExit("Controller exited; inspect durable log")
print(json.dumps(record, indent=2))
