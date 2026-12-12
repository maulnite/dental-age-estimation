"""Epoch/sample-local photometric draws; frozen baseline geometry and RNG stay intact."""
import hashlib
import random

import torch
from torchvision.transforms import functional as F

from .representation import RepresentationDataset

STYLE = {"brightness": [.75, 1.25], "contrast": [.70, 1.30], "gamma": [.75, 1.30],
         "gamma_probability": .6, "order": "random_brightness_contrast_then_gamma",
         "placement": "after_baseline_affine_autocontrast_before_tensor_normalization",
         "rng": "sha256_seed_epoch_sample_id_local_python_rng_v1", "synchronized_views": True}


def style_parameters(sample_id, epoch, seed=20260903, settings=STYLE):
    if not isinstance(epoch, int) or epoch < 1:
        raise ValueError("Training style requires a positive integer epoch")
    digest = hashlib.sha256(f"style-v1|{seed}|{epoch}|{sample_id}".encode()).digest()
    rng = random.Random(digest)
    order = ["brightness", "contrast"]
    rng.shuffle(order)
    brightness = rng.uniform(*settings["brightness"])
    contrast = rng.uniform(*settings["contrast"])
    gamma = rng.uniform(*settings["gamma"]) if rng.random() < settings["gamma_probability"] else 1.
    return {"brightness": brightness, "contrast": contrast, "gamma": gamma, "order": order}


def apply_style(image, parameters):
    for name in parameters["order"]:
        value = parameters[name]
        if value != 1.:
            image = (F.adjust_brightness if name == "brightness" else F.adjust_contrast)(image, value)
    if parameters["gamma"] != 1.:
        image = F.adjust_gamma(image, parameters["gamma"])
    return image


class StyleTail:
    def __init__(self, baseline):
        self.baseline = baseline
        self.parameters = None

    def __call__(self, image):
        if self.parameters is None:
            raise ValueError("Set per-image style parameters before transforming")
        # Keep the existing affine/autocontrast sequence and its exact torch draws.
        for operation in self.baseline.transforms[:-2]:
            image = operation(image)
        image = apply_style(image, self.parameters)
        for operation in self.baseline.transforms[-2:]:
            image = operation(image)
        return image


class StyleDataset(RepresentationDataset):
    def __init__(self, frame, root, variant, train, settings=STYLE, seed=20260903, epoch=None):
        super().__init__(frame, root, variant, train)
        self.settings, self.seed, self.epoch = settings, seed, epoch
        if train:
            if not isinstance(epoch, int) or epoch < 1:
                raise ValueError("Training dataset needs an explicit epoch")
            self.tail = StyleTail(self.tail)

    def __getitem__(self, index):
        if self.train:
            self.tail.parameters = style_parameters(self.frame.iloc[index].sample_id, self.epoch, self.seed, self.settings)
        # Original loading, label-free geometry and dual-view RNG replay are unchanged.
        return super().__getitem__(index)
