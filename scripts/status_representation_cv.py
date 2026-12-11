"""Read existing 08E queue state without starting or changing experiments."""
import json
from pathlib import Path
import pandas as pd

root = Path("runs/stage08e-representation-fivefold-v1")
state = json.loads((root/"status.json").read_text())
print(json.dumps({k: state.get(k) for k in ["status", "active_job", "started_at", "updated_at", "controller_pid", "error", "completed_at"]}, indent=2))
for name, entry in state["jobs"].items():
    row = {"job": name, "status": entry["status"]}
    if "result" in entry:
        result = entry["result"]
        row.update(best_mae=result["metrics"]["mae"], best_epoch=result["best_epoch"], epochs=result["completed_epochs"], run_id=result["run_id"])
    elif entry["status"] == "running":
        directory = Path(entry["directory"])
        try:
            history = pd.read_csv(directory/"history.csv")
            last = history.iloc[-1]
            row.update(epoch=int(last.epoch), latest_mae=float(last.val_mae), best_mae=float(history.val_mae.min()),
                optimizer_steps=int(last.optimizer_steps), prediction_std=float(last.val_prediction_std))
        except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, IndexError):
            row["history"] = "initializing or being updated"
        pointer = directory/"wandb-run.json"
        if pointer.exists():
            row["wandb"] = json.loads(pointer.read_text())
    print(json.dumps(row))
if state.get("result"):
    print(json.dumps({"summary": state["result"]}, indent=2))
