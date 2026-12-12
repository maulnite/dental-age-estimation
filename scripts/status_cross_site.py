"""Read status of the existing source-only cross-site queue."""
import json
from pathlib import Path
import pandas as pd
root = Path("runs/stage03-cross-site-dualview-v1")
state = json.loads((root/"status.json").read_text())
print(json.dumps({k: state.get(k) for k in ["status", "active_direction", "controller_pid", "started_at", "updated_at", "completed_at", "error"]}, indent=2))
for direction, job in state["jobs"].items():
    row = {"direction": direction, "status": job["status"]}
    p = root/"jobs"/direction
    if (p/"wandb-run.json").exists(): row["wandb"] = json.loads((p/"wandb-run.json").read_text())
    try:
        h = pd.read_csv(p/"history.csv")
        r = h.iloc[-1]
        row.update(epoch=int(r.epoch), source_validation_mae=float(r.mae), prediction_std=float(r.prediction_std), optimizer_updates=int(r.optimizer_updates))
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, IndexError): pass
    if "result" in job: row.update(selection=job["result"]["selection"], target_metrics=job["result"]["metrics"]["target"])
    print(json.dumps(row))
if "result" in state: print(json.dumps({"summary": state["result"]}, indent=2))
