"""Use the configured research workspace; never fall back silently to offline."""
import os
from pathlib import Path
import random
from string import ascii_lowercase, digits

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


def isolate_artifact_ids():
    """Backport W&B #11039 for the pinned 0.23.1 SDK without editing packages."""
    import wandb
    if getattr(wandb, "__version__", None) != "0.23.1":
        return False
    from wandb.sdk.artifacts import artifact as artifact_module
    from wandb.sdk.lib import runid
    if getattr(runid.generate_fast_id, "_dental_age_seed_safe", False):
        return True
    generator = random.Random()
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=generator.seed)

    def generate_fast_id(length=8):
        return "".join(generator.choices(ascii_lowercase + digits, k=length))

    generate_fast_id._dental_age_seed_safe = True
    runid.generate_fast_id = generate_fast_id
    artifact_module.generate_fast_id = generate_fast_id
    return True


def start_run(config, directory, job_type, name, run_id=None, resume=False):
    configure_storage()
    import wandb
    isolate_artifact_ids()
    settings = {**DEFAULT, **config.get("tracking", {})}
    mode = settings["mode"]
    if mode not in {"online", "offline", "disabled"}:
        raise ValueError(f"Unsupported tracking mode: {mode}")
    if resume and (mode != "online" or not run_id):
        raise ValueError("Upload recovery requires an explicit existing online run ID")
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
        name=name, id=run_id, resume=("must" if resume else "never") if mode == "online" else None, mode=mode, config=config,
        dir=str(directory), save_code=False,
        settings=wandb.Settings(init_timeout=60, disable_code=True),
    )


def log_files(run, name, kind, paths, metadata=None):
    import wandb
    isolate_artifact_ids()
    artifact = wandb.Artifact(name, type=kind, metadata=metadata or {})
    for path in paths:
        path = Path(path)
        if path.is_file():
            artifact.add_file(str(path), name=path.name)
    logged = run.log_artifact(artifact)
    # Confirm checkpoint backups immediately instead of discovering upload errors
    # only after the entire training run has completed.
    if kind == "checkpoint" and run.settings.mode == "online":
        logged.wait()
    return logged
