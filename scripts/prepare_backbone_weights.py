"""Download official checkpoints, using hf-orie for HF, and pin exact bytes."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.backbones import REGISTRY
from dental_age.provenance import file_hash, utc_now, write_json


def main():
    import torch
    from torchvision import models as tvm
    destination = Path("artifacts/backbone-preflight")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "weights.json"
    if output.exists():
        stored = json.loads(output.read_text())
        for model_id, record in stored["models"].items():
            if file_hash(record["path"]) != record["sha256"]:
                raise ValueError("Existing pinned checkpoint changed")
        if set(stored["models"]) != set(REGISTRY):
            raise ValueError("Checkpoint registry changed")
        print(output)
        return
    torch.hub.set_dir(str(Path("artifacts/torch-cache").resolve()))
    for variable, location in {"HF_HUB_CACHE": "artifacts/hf-cache/hub", "HF_XET_CACHE": "artifacts/hf-cache/xet"}.items():
        os.environ[variable] = str(Path(location).resolve())
        Path(location).mkdir(parents=True, exist_ok=True)
    records = {}
    for model_id, spec in REGISTRY.items():
        print("Preparing", model_id, flush=True)
        if spec["library"] == "torchvision":
            enum = getattr(tvm.get_model_weights(spec["architecture"]), spec["weights"])
            filename = enum.url.rsplit("/", 1)[1]
            path = Path(torch.hub.get_dir()) / "checkpoints" / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            prefix = re.search(r"-([a-f0-9]+)\.", filename).group(1)
            # torchvision 0.14.1 retains the old B0 filename with the wrong hash
            # suffix; upstream #7744 documents the exact actual bytes below.
            known_full_sha = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934" if model_id == "efficientnet_b0_imagenet" else None
            if not path.exists():
                temporary = path.with_suffix(path.suffix + ".download")
                torch.hub.download_url_to_file(enum.url, str(temporary), hash_prefix=known_full_sha or prefix)
                temporary.replace(path)
            if not file_hash(path).startswith(known_full_sha or prefix):
                raise ValueError("Official torchvision filename hash mismatch")
            record = {"url": enum.url, "weights_enum": str(enum)}
            if known_full_sha:
                record["legacy_filename_hash_correction"] = "https://github.com/pytorch/vision/issues/7744"
        else:
            from huggingface_hub import HfApi
            token = (Path.home() / ".config/hf-orie/token").read_text().strip()
            info = HfApi().model_info(spec["repo"], token=token)
            path = Path("artifacts/pretrained") / model_id / "model.safetensors"
            subprocess.run(["hf-orie", "download", spec["repo"], "model.safetensors", "config.json",
                            "--revision", info.sha, "--local-dir", str(path.parent),
                            "--cache-dir", "artifacts/hf-cache/hub", "--max-workers", "2", "--quiet"], check=True)
            record = {"repo_id": spec["repo"], "revision": info.sha, "filename": path.name,
                      "config_sha256": file_hash(path.parent / "config.json")}
        record.update(library=spec["library"], architecture=spec["architecture"],
                      path=str(path.resolve().relative_to(Path.cwd().resolve())), sha256=file_hash(path), bytes=path.stat().st_size)
        records[model_id] = record
        write_json(destination / "weight-download-progress.json", {"updated_at": utc_now(), "models": records})
    write_json(output, {"created_at": utc_now(), "models": records})
    print(output)


if __name__ == "__main__":
    main()
