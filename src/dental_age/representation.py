"""Label-free panorama geometry and shared-backbone global/local models for 08C."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms as T

from .backbones import build_backbone, StandardizedHead
from .training import transforms

VARIANTS = ["stretch_256", "letterbox_256", "letterbox_320", "dualview_320"]
CROP = {"threshold": 5, "minimum_nonblack_pixels": 100, "x_left": .04, "x_right": .96, "y_top": .18, "y_bottom": .92}


def content_bbox(image):
    ys, xs = np.where(np.asarray(image.convert("L")) > CROP["threshold"])
    if len(xs) < CROP["minimum_nonblack_pixels"]:
        return (0, 0, image.width, image.height)
    return (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))


def crop_bbox(image):
    if image.width < 2 or image.height < 2:
        raise ValueError("Dental crop requires at least a 2×2 image")
    x0, y0, x1, y1 = content_bbox(image)
    left = max(0, min(round(x0+CROP["x_left"]*(x1-x0)), image.width-2))
    right = max(left+2, min(round(x0+CROP["x_right"]*(x1-x0)), image.width))
    top = max(0, min(round(y0+CROP["y_top"]*(y1-y0)), image.height-2))
    bottom = max(top+2, min(round(y0+CROP["y_bottom"]*(y1-y0)), image.height))
    return (left, top, right, bottom)


def letterbox(image, height, width):
    image = image.convert("RGB")
    scale = min(width/image.width, height/image.height)
    size = (max(1, round(image.width*scale)), max(1, round(image.height*scale)))
    resized = image.resize(size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), color=(0, 0, 0))
    canvas.paste(resized, ((width-size[0])//2, (height-size[1])//2))
    return canvas


def views(image, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown frozen representation variant")
    image = image.convert("RGB")
    height, width = (256, 512) if variant.endswith("256") else (320, 640)
    if variant == "stretch_256":
        return [T.Resize((height, width))(image)]
    result = [letterbox(image, height, width)]
    if variant == "dualview_320":
        result.append(letterbox(image.crop(crop_bbox(image)), height, width))
    return result


class RepresentationDataset(Dataset):
    def __init__(self, frame, root, variant, train):
        self.frame, self.root, self.variant, self.train = frame.reset_index(drop=True), Path(root), variant, train
        h, w = (256, 512) if variant.endswith("256") else (320, 640)
        # Reuse the exact frozen baseline augmentation/normalization after geometry.
        self.tail = T.Compose(transforms({"height": h, "width": w, "augmentation": "baseline"}, train).transforms[1:])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = (self.root / row.image_path).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Image left the project dataset root")
        with Image.open(path) as image:
            prepared = views(image, self.variant)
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


class DualViewModel(StandardizedHead):
    def __init__(self, backbone, dimensions, mean, std):
        super().__init__(backbone, 3*dimensions, mean, std)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 2:
            raise ValueError("Expected batch × 2 × channels × height × width")
        first, second = self.backbone(x[:, 0]), self.backbone(x[:, 1])
        fusion = torch.cat([first, second, torch.abs(first-second)], dim=1)
        z = self.head(fusion).reshape(-1)
        return z.float()*self.age_std+self.age_mean


def build_representation(config, standardization):
    if config["representation"]["variant"] == "dualview_320":
        backbone = build_backbone(config["model"]["id"], config["model"]["weights_manifest"], feature_only=True)
        return DualViewModel(backbone, 768, **standardization)
    return build_backbone(config["model"]["id"], config["model"]["weights_manifest"], age_standardization=standardization)
