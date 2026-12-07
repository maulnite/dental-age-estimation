import hashlib
import importlib.metadata
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from dental_age.pixel_cache import PixelCache
from dental_age.provenance import file_hash, write_json
from dental_age.training import DentalDataset, seed_worker, transforms


def fixture_cache(root):
    directory = root / "cache"
    directory.mkdir()
    (root / "images").mkdir()
    config = {"height": 32, "width": 64, "augmentation": "baseline"}
    rng = np.random.default_rng(7)
    rows, pixels, index = [], [], []
    resize = transforms(config, False).transforms[0]
    for i in range(8):
        mode = ["L", "RGB", "RGBA"][i % 3]
        shape = (57 + i * 9, 123 + i * 13)
        if mode != "L":
            shape += (3 if mode == "RGB" else 4,)
        path = root / f"images/{i}.png"
        Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8), mode=mode).save(path)
        with Image.open(path) as image:
            canonical = np.asarray(resize(image.convert("RGB"))).copy()
        pixels.append(canonical)
        index.append({"sample_id": f"sample-{i}", "resized_sha256": hashlib.sha256(canonical.tobytes()).hexdigest()})
        rows.append({"sample_id": f"sample-{i}", "image_path": str(path.relative_to(root)), "age_years": 10 + i})
    np.save(directory / "images.npy", np.stack(pixels), allow_pickle=False)
    write_json(directory / "index.json", index)
    audit = {"height": 32, "width": 64, "all_resized_pixels_verified": True,
             "environment": {"packages": {name: importlib.metadata.version(name) for name in ("Pillow", "torchvision")}},
             "files": {name: file_hash(directory / name) for name in ("images.npy", "index.json")}}
    write_json(directory / "audit.json", audit)
    specification = {"audit": str(directory / "audit.json"), "audit_sha256": file_hash(directory / "audit.json")}
    return pd.DataFrame(rows), config, specification


@pytest.mark.parametrize("epoch", [1, 7, 20])
def test_cached_loader_is_tensor_identical_with_shuffled_seeded_workers(tmp_path, epoch):
    frame, config, specification = fixture_cache(tmp_path)
    cache = PixelCache(specification, frame, config)
    datasets = [DentalDataset(frame, tmp_path, transforms(config, True)),
                DentalDataset(frame, tmp_path, transforms(config, True), cache=cache)]
    outputs = []
    for dataset in datasets:
        random.seed(20260903)
        torch.manual_seed(20260903)
        loader = DataLoader(dataset, batch_size=3, shuffle=True, num_workers=2,
                            worker_init_fn=seed_worker,
                            generator=torch.Generator().manual_seed(20260903 + epoch))
        outputs.append(list(loader))
    for original, cached in zip(*outputs):
        assert original["sample_id"] == cached["sample_id"]
        assert torch.equal(original["age"], cached["age"])
        assert torch.equal(original["image"], cached["image"])


def test_cached_validation_inputs_are_tensor_identical(tmp_path):
    frame, config, specification = fixture_cache(tmp_path)
    cache = PixelCache(specification, frame, config)
    original = DentalDataset(frame, tmp_path, transforms(config, False))
    cached = DentalDataset(frame, tmp_path, transforms(config, False), cache=cache)
    for i in range(len(frame)):
        assert torch.equal(original[i]["image"], cached[i]["image"])


def test_cache_rejects_modified_data_and_wrong_geometry(tmp_path):
    frame, config, specification = fixture_cache(tmp_path)
    with pytest.raises(ValueError, match="geometry"):
        PixelCache(specification, frame, {**config, "width": 65})
    with (Path(specification["audit"]).parent / "images.npy").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="files changed"):
        PixelCache(specification, frame, config)


def test_cache_rejects_missing_sample_or_changed_audit(tmp_path):
    frame, config, specification = fixture_cache(tmp_path)
    frame.loc[0, "sample_id"] = "not-in-cache"
    with pytest.raises(ValueError, match="membership"):
        PixelCache(specification, frame, config)
    Path(specification["audit"]).write_text("{}")
    with pytest.raises(ValueError, match="audit changed"):
        PixelCache(specification, frame, config)
