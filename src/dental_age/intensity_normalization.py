"""Per-original-image percentile/CLAHE normalization with frozen RAW geometry."""
import hashlib
import importlib.metadata

import cv2
import numpy as np
from PIL import Image
import torch

from .provenance import environment as base_environment
from .representation import RepresentationDataset, crop_bbox, letterbox

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

INTENSITY = {
    "grayscale": "Pillow_L", "percentiles": [1,99], "percentile_method": "linear",
    "scaling": "clip_float32_to_0_1_multiply_255_truncate_uint8",
    "constant_image": "retain_gray_before_clahe", "clahe_clip_limit": 2.0,
    "clahe_tile_grid_size": [8,8], "output": "repeat_gray_to_RGB",
    "placement": "whole_original_before_crop_and_letterbox",
    "geometry": "crop_bbox_from_raw_image", "apply_to": ["train","source_validation","target"],
    "fitted_population_statistics": False,
}


def runtime():
    return {"opencv_python_headless": importlib.metadata.version("opencv-python-headless"),
        "opencv": cv2.__version__, "numpy": np.__version__, "opencv_threads": cv2.getNumThreads(),
        "opencv_opencl": cv2.ocl.useOpenCL(),
        "opencv_build_sha256": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest()}


def environment():
    # Keep the frozen base package record intact; add the new dependency explicitly.
    return {**base_environment(), "intensity_preprocessing": runtime()}


def normalize_image(image, settings=INTENSITY):
    if settings != INTENSITY:
        raise ValueError("Unregistered intensity normalization")
    gray = np.array(image.convert("L"))
    lo, hi = np.percentile(gray, [1,99], method="linear")
    if hi <= lo:
        scaled = gray.copy()
    else:
        scaled = (np.clip((gray.astype(np.float32)-lo)/(hi-lo),0,1)*255).astype(np.uint8)
    enhanced = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(scaled)
    return Image.fromarray(np.stack([enhanced]*3,axis=-1))


def normalized_views(image, variant, settings=INTENSITY):
    if variant != "dualview_320":
        raise ValueError("This intensity screen requires frozen dualview_320")
    raw = image.convert("RGB")
    bbox = crop_bbox(raw)
    normalized = normalize_image(raw, settings)
    # Normalize the whole original once; preserve the control's pixel coordinates.
    return [letterbox(normalized,320,640),letterbox(normalized.crop(bbox),320,640)]


class NormalizedDataset(RepresentationDataset):
    def __init__(self, frame, root, variant, train, settings=INTENSITY):
        super().__init__(frame,root,variant,train)
        if variant != "dualview_320" or settings != INTENSITY:
            raise ValueError("Unregistered normalized dataset")
        self.settings = settings

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = (self.root / row.image_path).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Image left the project dataset root")
        with Image.open(path) as image:
            prepared = normalized_views(image, self.variant, self.settings)
        before = torch.get_rng_state()
        first = self.tail(prepared[0])
        if len(prepared) == 2:
            after = torch.get_rng_state()
            # Same affine/autocontrast draws across views; preserve the global-view
            # RNG stream of the single-view control, including for the next image.
            torch.set_rng_state(before)
            second = self.tail(prepared[1])
            torch.set_rng_state(after)
            first = torch.stack([first, second])
        return {"image": first, "age": torch.tensor(float(row.age_years), dtype=torch.float32), "sample_id": row.sample_id}
