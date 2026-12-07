"""Print concise local progress without importing the ML runtime or credentials."""
import csv
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    batch = root / "runs/baseline-efficientnet-fivefold-v1"
    state_file = batch / "status.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    print(f"Study: {state.get('status', 'initializing')}")
    if state.get("error"):
        print(f"Controller error: {state['error']}")
    for fold in range(5):
        record = state.get("folds", {}).get(str(fold), {})
        directory = root / record["directory"] if record.get("directory") else None
        if directory is None:
            candidates = []
            for path in (root / "runs").glob(f"*-baseline-efficientnet-development-f{fold}-*"):
                config = path / "config.json"
                if config.exists() and json.loads(config.read_text()).get("scope") == "development-baseline":
                    candidates.append(path)
            if len(candidates) == 1:
                directory = candidates[0]
        history = directory / "history.csv" if directory else None
        if history and history.exists():
            with history.open() as stream:
                rows = list(csv.DictReader(stream))
            if rows:
                best = min(float(row["val_mae"]) for row in rows)
                status = record.get("status", "running")
                print(f"Fold {fold}: {status}; epoch {rows[-1]['epoch']}/20; best validation MAE {best:.4f}")
                continue
        print(f"Fold {fold}: {record.get('status', 'queued')}")
    metrics = batch / "aggregate/metrics.json"
    if metrics.exists():
        result = json.loads(metrics.read_text())
        print(f"Pooled OOF: MAE {result['model']['mae']:.4f}; RMSE {result['model']['rmse']:.4f}; n={result['model']['n']}")


if __name__ == "__main__":
    main()
