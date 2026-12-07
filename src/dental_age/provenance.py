"""Small provenance records that never capture environment credentials."""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def environment():
    packages = {}
    for name in ["numpy", "pandas", "scikit-learn", "Pillow", "PyYAML", "torch",
                 "torchvision", "timm", "wandb", "huggingface-hub", "pytest"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "packages": packages}


def git_state():
    def git(*args):
        result = subprocess.run(["git", *args], text=True, capture_output=True)
        return result.stdout.strip() if result.returncode == 0 else None
    return {"commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
            "remote": git("remote", "get-url", "origin")}


def utc_now():
    return datetime.now(timezone.utc).isoformat()

