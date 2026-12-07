"""Read durable job status without importing Torch or contacting W&B."""
import argparse
import csv
import json
from pathlib import Path


def alive(pid, expected):
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().split(") ", 1)[1].split()
        return fields[0] != "Z" and fields[19] == expected
    except (FileNotFoundError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="runs/backbone-study-single-seed-v1")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    batch = Path(args.directory)
    if not (batch / "status.json").exists():
        raise SystemExit("No controller status yet; inspect launch.json/controller.log")
    state = json.loads((batch / "status.json").read_text())
    running = alive(state["controller_pid"], state["controller_start_ticks"])
    if args.json:
        print(json.dumps({**state, "controller_alive": running}, indent=2))
        return
    counts = {}
    for job in state["jobs"].values():
        counts[job["status"]] = counts.get(job["status"], 0) + 1
    print(f"Study: {state['status']}; controller PID {state['controller_pid']}; alive={running}; seed={state['seed']}")
    print("Jobs:", ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    active = state.get("active_job")
    if active:
        job = state["jobs"][active]
        directory = Path(job["directory"])
        print(f"Active: {active}; PID {job.get('pid')}; alive={alive(job.get('pid'),job.get('process_start_ticks'))}")
        if (directory / "history.csv").exists():
            with (directory / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            if history:
                row = history[-1]
                print(f"Epoch {row['epoch']}/20; validation MAE={float(row['val_mae']):.4f}; optimizer updates={row['optimizer_steps']}")
        if (directory / "feature-progress.json").exists():
            progress = json.loads((directory / "feature-progress.json").read_text())
            print(f"Frozen features: {progress['images']}/{progress['total']} images")
        if (directory / "wandb-run.json").exists():
            print("W&B:", json.loads((directory / "wandb-run.json").read_text())["url"])
        print("Log:", batch / "logs" / f"{active}.log")
    if state.get("error"):
        print(f"Error: {state['error_type']}: {state['error']}")
    print("Updated:", state["updated_at"])
    if not running and state["status"] not in {"complete", "failed"}:
        print("Controller is no longer alive; inspect logs before any restart.")


if __name__ == "__main__":
    main()
