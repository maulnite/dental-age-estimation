"""Read 08F progress without starting any fitting."""
import json
from pathlib import Path

root = Path("runs/stage08f-dual-fusion-v1")
state = json.loads((root/"status.json").read_text())
print(json.dumps({k: state.get(k) for k in ["status", "pid", "started_at", "updated_at", "completed_at", "run_id", "wandb_url", "error"]}, indent=2))
if state.get("result"):
    result = state["result"]
    print(json.dumps({"oof_mae": {m: v["mae"] for m, v in result["metrics"].items()},
        "primary_comparison": result["primary_comparison"], "summary": result["wandb_url"]}, indent=2))
