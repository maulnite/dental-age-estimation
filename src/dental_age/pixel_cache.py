"""Lossless cache of the baseline's deterministic RGB resize, never uploaded."""
import json
import importlib.metadata
from pathlib import Path

import numpy as np

from .provenance import file_hash


class PixelCache:
    def __init__(self, specification, frame, image_config):
        audit_path = Path(specification["audit"])
        if file_hash(audit_path) != specification["audit_sha256"]:
            raise ValueError("Pixel cache audit changed")
        audit = json.loads(audit_path.read_text())
        if not audit.get("all_resized_pixels_verified"):
            raise ValueError("Pixel cache equivalence has not been verified")
        for package in ("Pillow", "torchvision"):
            if audit["environment"]["packages"][package] != importlib.metadata.version(package):
                raise ValueError(f"Pixel cache library version differs: {package}")
        if audit["height"] != image_config["height"] or audit["width"] != image_config["width"]:
            raise ValueError("Pixel cache geometry differs from the training resize")
        root = audit_path.parent.resolve()
        paths = {}
        for name in ("images.npy", "index.json"):
            path = (root / name).resolve()
            if not path.is_relative_to(root) or file_hash(path) != audit["files"][name]:
                raise ValueError("Pixel cache files changed")
            paths[name] = path
        index = json.loads(paths["index.json"].read_text())
        self.lookup = {record["sample_id"]: i for i, record in enumerate(index)}
        if len(self.lookup) != len(index) or not set(frame.sample_id).issubset(self.lookup):
            raise ValueError("Pixel cache sample membership differs")
        self.pixels = np.load(paths["images.npy"], mmap_mode="r", allow_pickle=False)
        if self.pixels.shape != (len(index), image_config["height"], image_config["width"], 3) or self.pixels.dtype != np.uint8:
            raise ValueError("Pixel cache shape or dtype differs")
        self.audit = audit

    def image(self, sample_id):
        from PIL import Image
        return Image.fromarray(self.pixels[self.lookup[sample_id]], mode="RGB")
