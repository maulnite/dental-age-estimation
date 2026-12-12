"""Inspect the existing two-arm tail continuation queue."""
import json
from pathlib import Path
import pandas as pd

root = Path("runs/stage08g1-tail-screen-v1")
state = json.loads((root/"status.json").read_text())
print(json.dumps({k: state.get(k) for k in ["status", "active_arm", "controller_pid", "started_at", "updated_at", "completed_at", "error"]}, indent=2))
for arm, job in state["jobs"].items():
    row = {"arm": arm, "status": job["status"]}
    directory = root/"jobs"/arm
    pointer = directory/"wandb-run.json"
    if pointer.exists(): row["wandb"] = json.loads(pointer.read_text())
    try:
        history = pd.read_csv(directory/"history.csv")
        last = history.iloc[-1]
        row.update(epoch=int(last.epoch), latest_mae=float(last.mae), latest_tail45=float(last.tail_45plus_macro_mae),
            latest_prediction_std=float(last.prediction_std), optimizer_updates=int(last.optimizer_updates), safe=bool(last.safe))
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, IndexError): pass
    if "result" in job: row["selection"] = job["result"]["selection"]
    print(json.dumps(row))
if state.get("result"): print(json.dumps({"summary": state["result"]}, indent=2))
