"""Use the configured research workspace; never fall back silently to offline."""
import os
from pathlib import Path

DEFAULT = {
    "entity": "orieabyanm-brawijaya-university",
    "project": "orie-dental-age-estimation",
    "base_url": "https://api.wandb.ai",
    "mode": "online",
}


def configure_storage(root=None):
    """Keep W&B logs, cache, staging, and downloads in the project workspace."""
    root = Path(root or Path.cwd()).resolve()
    locations = {
        "WANDB_DIR": root / "runs" / "wandb",
        "WANDB_CACHE_DIR": root / "artifacts" / "wandb-cache",
        "WANDB_DATA_DIR": root / "artifacts" / "wandb-staging",
        "WANDB_ARTIFACT_DIR": root / "artifacts" / "wandb-downloads",
        "WANDB_CONFIG_DIR": root / "artifacts" / "wandb-config",
    }
    for variable, directory in locations.items():
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(directory)
    return {variable: str(directory) for variable, directory in locations.items()}


def start_run(config, directory, job_type, name, run_id=None):
    configure_storage()
    import wandb
    settings = {**DEFAULT, **config.get("tracking", {})}
    mode = settings["mode"]
    if mode not in {"online", "offline", "disabled"}:
        raise ValueError(f"Unsupported tracking mode: {mode}")
    # Pin the existing service explicitly rather than inheriting another account's endpoint.
    os.environ["WANDB_BASE_URL"] = settings["base_url"]
    if mode == "online" and settings.get("credential_source", "project") == "project":
        secret = Path(".secrets/wandb-api-key")
        key = os.environ.get("WANDB_API_KEY")
        if not key and secret.is_file():
            key = secret.read_text().strip()
        if not key:
            raise RuntimeError("W&B project credential missing. Run .venv/bin/python scripts/login_wandb.py; shared server credentials are not used by default.")
        os.environ["WANDB_API_KEY"] = key
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return wandb.init(
        entity=settings["entity"], project=settings["project"],
        group=settings.get("group", "server-reproduction"), job_type=job_type,
        name=name, id=run_id, resume="never" if mode == "online" else None, mode=mode, config=config,
        dir=str(directory), save_code=False,
        settings=wandb.Settings(init_timeout=60, disable_code=True),
    )


def log_files(run, name, kind, paths, metadata=None):
    import wandb
    artifact = wandb.Artifact(name, type=kind, metadata=metadata or {})
    for path in paths:
        path = Path(path)
        if path.is_file():
            artifact.add_file(str(path), name=path.name)
    return run.log_artifact(artifact)
