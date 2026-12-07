"""Cache only the existing deterministic resize; audit every cached RGB byte."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.data import load_config, load_development
from dental_age.provenance import environment, file_hash, git_state, utc_now, write_json
from dental_age.tracking import log_files, start_run
from dental_age.training import transforms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output", default="data/cache/baseline-rgb-256x512-v1")
    args = parser.parse_args()
    config = load_config(args.config)
    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    stamp = utc_now().replace(":", "").replace("-", "")
    run_dir = Path("runs") / f"pixel-cache-audit-{stamp}"
    tracking = {"tracking": {**config["tracking"], "group": "server-preprocessing-audit"},
                "scope": "deterministic-preprocessing-cache-not-training"}
    with start_run(tracking, run_dir, "preprocessing-audit", "baseline-resize-cache-audit") as run:
        frame, image_root, data_audit = load_development(config["data"]["prepared_dir"])
        height, width = config["image"]["height"], config["image"]["width"]
        resize = transforms(config["image"], False).transforms[0]
        pixels = np.lib.format.open_memmap(output / "images.npy", mode="w+", dtype=np.uint8,
                                           shape=(len(frame), height, width, 3))
        records = []
        start = time.monotonic()
        for i, row in enumerate(frame.itertuples()):
            with Image.open(image_root / row.image_path) as image:
                canonical = np.asarray(resize(image.convert("RGB"))).copy()
            pixels[i] = canonical
            records.append({"sample_id": row.sample_id, "resized_sha256": hashlib.sha256(canonical.tobytes()).hexdigest()})
            if (i + 1) % 100 == 0:
                run.log({"cached_images": i + 1})
                print(json.dumps({"cached_images": i + 1, "total": len(frame)}), flush=True)
        pixels.flush()
        del pixels
        write_json(output / "index.json", records)
        # Read back the file and compare every row against the canonical resize
        # hashes computed directly from the original images above.
        restored = np.load(output / "images.npy", mmap_mode="r", allow_pickle=False)
        for i, record in enumerate(records):
            if hashlib.sha256(restored[i].tobytes()).hexdigest() != record["resized_sha256"]:
                raise RuntimeError("Cached pixels differ from the original RGB resize")
        del restored
        audit = {"created_at": utc_now(), "scope": tracking["scope"], "git": git_state(),
                 "environment": environment(), "source_manifest_sha256": data_audit["files"]["development.csv"],
                 "height": height, "width": width, "channels": 3, "dtype": "uint8", "images": len(frame),
                 "all_resized_pixels_verified": True, "verified_images": len(frame),
                 "deterministic_transform": "PIL RGB conversion then the existing torchvision Resize",
                 "build_seconds": time.monotonic() - start,
                 "files": {name: file_hash(output / name) for name in ("images.npy", "index.json")},
                 "radiographs_uploaded": False}
        write_json(output / "audit.json", audit)
        run.summary.update({"verified_images": len(frame), "all_resized_pixels_verified": True,
                            "cache_bytes": (output / "images.npy").stat().st_size, "radiographs_uploaded": False})
        artifact = log_files(run, "baseline-resize-cache-audit-v1", "data-provenance", [output / "audit.json"])
        artifact.wait()
        write_json(run_dir / "result.json", {"status": "complete", "wandb_url": run.url, "artifact": artifact.qualified_name,
                   "audit": str(output / "audit.json"), "audit_sha256": file_hash(output / "audit.json")})
        print(json.dumps({"audit": str(output / "audit.json"), "audit_sha256": file_hash(output / "audit.json"),
                          "images": len(frame), "wandb_url": run.url}, indent=2), flush=True)


if __name__ == "__main__":
    main()
