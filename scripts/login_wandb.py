"""Prompt locally for the research account key; never modify ~/.netrc."""
import getpass
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.tracking import configure_storage


def main():
    secret = Path(__file__).resolve().parents[1] / ".secrets/wandb-api-key"
    if secret.exists():
        raise SystemExit("Project credential already exists; refusing to overwrite it.")
    configure_storage(secret.parents[1])
    os.environ["WANDB_BASE_URL"] = "https://api.wandb.ai"
    import wandb
    print("Open https://wandb.ai/authorize while signed into your own research account.")
    key = getpass.getpass("W&B API key for your research account (hidden): ").strip()
    if not key:
        raise SystemExit("No key entered")
    try:
        viewer = wandb.Api(api_key=key, timeout=30).viewer
    except Exception as error:
        raise SystemExit(f"Account verification failed ({type(error).__name__}); no credential saved.") from None
    print("Verified W&B account:", viewer.username)
    secret.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(secret, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(key + "\n")
    print("Saved project credential. Shared server credentials were not changed.")


if __name__ == "__main__":
    main()
