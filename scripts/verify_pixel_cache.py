"""Reproduce the real-data, seeded raw-versus-cached input equivalence check."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dental_age.data import load_config, load_development
from dental_age.pixel_cache import PixelCache
from dental_age.provenance import file_hash, git_state, utc_now, write_json
from dental_age.training import DentalDataset, seed_worker, transforms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--audit", default="data/cache/baseline-rgb-256x512-v1/audit.json")
    parser.add_argument("--output", help="Use a new path when the frozen proof already exists")
    args = parser.parse_args()
    audit = Path(args.audit)
    output = Path(args.output) if args.output else audit.parent / "augmentation-equivalence.json"
    if output.exists():
        raise SystemExit("Equivalence proof exists; select a new output path to preserve it.")
    config = load_config(args.config)
    torch.set_num_threads(config["training"]["cpu_threads"])
    frame, root, data_audit = load_development(config["data"]["prepared_dir"])
    specification = {"audit": str(audit), "audit_sha256": file_hash(audit)}
    cache = PixelCache(specification, frame, config["image"])
    if cache.audit["source_manifest_sha256"] != data_audit["files"]["development.csv"]:
        raise SystemExit("Cache and development manifest differ")
    subset = frame.iloc[np.linspace(0, len(frame) - 1, min(40, len(frame)), dtype=int)].copy()
    pairs = 0
    for epoch in (1, 7, 20):
        outputs = []
        for cached in (None, cache):
            dataset = DentalDataset(subset, root, transforms(config["image"], True), cache=cached)
            loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=2,
                                worker_init_fn=seed_worker,
                                generator=torch.Generator().manual_seed(config["seed"] + epoch))
            outputs.append(list(loader))
        for original, resized in zip(*outputs):
            if original["sample_id"] != resized["sample_id"] or not torch.equal(original["age"], resized["age"]) or not torch.equal(original["image"], resized["image"]):
                raise SystemExit("Raw and cached input tensors differ")
            pairs += len(original["sample_id"])
    proof = {"verified_at": utc_now(), "git": git_state(), "scope": "input-equivalence-not-training",
             "source_manifest_sha256": data_audit["files"]["development.csv"],
             "cache_audit_sha256": specification["audit_sha256"], "images_sampled": len(subset),
             "epochs": [1, 7, 20], "workers": 2, "batch_size": 16, "shuffle": True,
             "compared_image_tensor_pairs": pairs, "all_tensors_identical": True,
             "labels_and_order_identical": True, "radiographs_uploaded": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, proof)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
