"""Pinned pretrained model adapters; the original baseline trainer stays intact."""
import json
from pathlib import Path

import torch
from torch import nn
from torchvision import models as tvm

from .provenance import file_hash


REGISTRY = {
    "efficientnet_b0_imagenet": {"library": "torchvision", "architecture": "efficientnet_b0", "weights": "IMAGENET1K_V1", "features": 1280},
    "resnet50_imagenet": {"library": "torchvision", "architecture": "resnet50", "weights": "IMAGENET1K_V2", "features": 2048},
    "densenet121_imagenet": {"library": "torchvision", "architecture": "densenet121", "weights": "IMAGENET1K_V1", "features": 1024},
    "convnext_tiny_imagenet": {"library": "torchvision", "architecture": "convnext_tiny", "weights": "IMAGENET1K_V1", "features": 768},
    "vit_small_patch16_dinov3": {"library": "timm", "architecture": "vit_small_patch16_dinov3.lvd1689m", "repo": "timm/vit_small_patch16_dinov3.lvd1689m", "features": 384, "attention_precision": "FP32 QK/softmax/AV intermediates; other operations retain baseline FP16 AMP"},
    "convnext_tiny_dinov3": {"library": "timm", "architecture": "convnext_tiny.dinov3_lvd1689m", "repo": "timm/convnext_tiny.dinov3_lvd1689m", "features": 768},
}
DIAGNOSTIC_MODELS = ("efficientnet_b0_imagenet", "convnext_tiny_imagenet", "vit_small_patch16_dinov3", "convnext_tiny_dinov3")


def weight_record(model_id, manifest_path):
    spec = REGISTRY[model_id]
    manifest = json.loads(Path(manifest_path).read_text())
    record = manifest["models"][model_id]
    if record["library"] != spec["library"] or record["architecture"] != spec["architecture"]:
        raise ValueError("Pretrained model identity differs from the registry")
    path = Path(record["path"]).resolve()
    if not path.is_relative_to(Path.cwd().resolve()) or file_hash(path) != record["sha256"]:
        raise ValueError("Pinned pretrained checkpoint changed or left the workspace")
    return record


class StandardizedHead(nn.Module):
    """Return age in years; the criterion applies the exact z-space loss scale."""
    def __init__(self, backbone, dimensions, mean, std):
        super().__init__()
        if not std > 0:
            raise ValueError("Training age standard deviation must be positive")
        self.backbone = backbone
        self.head = nn.Sequential(nn.LayerNorm(dimensions), nn.Dropout(0.2), nn.Linear(dimensions, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("age_mean", torch.tensor(float(mean), dtype=torch.float32))
        self.register_buffer("age_std", torch.tensor(float(std), dtype=torch.float32))

    def forward(self, x):
        features = self.backbone(x)
        if features.ndim != 2:
            raise ValueError("Expected native pooled features, not flattened token sequences")
        z = self.head(features).reshape(-1)
        return z.float() * self.age_std + self.age_mean


class StandardizedHuber(nn.Module):
    def __init__(self, std, delta=5.0):
        super().__init__()
        self.std = float(std)
        if self.std <= 0:
            raise ValueError("Training age std must be positive")
        self.loss = nn.HuberLoss(delta=delta)

    def forward(self, age_prediction, age_target):
        # Huber((prediction-target)/std, delta/std) == Huber(prediction-target, delta)/std**2.
        return self.loss(age_prediction, age_target) / self.std ** 2


def build_backbone(model_id, manifest_path, feature_only=False, age_standardization=None):
    spec = REGISTRY[model_id]
    record = weight_record(model_id, manifest_path)
    features = feature_only or age_standardization is not None
    if spec["library"] == "torchvision":
        torch.hub.set_dir(str(Path("artifacts/torch-cache").resolve()))
        enum = getattr(tvm.get_model_weights(spec["architecture"]), spec["weights"])
        expected = Path(torch.hub.get_dir()) / "checkpoints" / enum.url.rsplit("/", 1)[1]
        if expected.resolve() != Path(record["path"]).resolve() or enum.url != record["url"]:
            raise ValueError("Torchvision checkpoint URL/cache identity differs")
        # Use the official loader, including DenseNet's legacy key conversion.
        model = getattr(tvm, spec["architecture"])(weights=enum)
        if spec["architecture"] == "efficientnet_b0":
            if features:
                model.classifier = nn.Identity()
            else:
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        elif spec["architecture"] == "resnet50":
            model.fc = nn.Identity() if features else nn.Linear(model.fc.in_features, 1)
        elif spec["architecture"] == "densenet121":
            model.classifier = nn.Identity() if features else nn.Linear(model.classifier.in_features, 1)
        else:
            model.classifier[2] = nn.Identity() if features else nn.Linear(model.classifier[2].in_features, 1)
    else:
        import timm
        model = timm.create_model(spec["architecture"], pretrained=True, num_classes=0,
                                  pretrained_cfg_overlay={"file": record["path"], "hf_hub_id": None, "url": ""})
        if model_id == "vit_small_patch16_dinov3":
            from .stable_attention import stabilize_dinov3_attention
            model = stabilize_dinov3_attention(model)
        if not features:
            model.reset_classifier(1)
    if age_standardization is not None:
        model = StandardizedHead(model, spec["features"], **age_standardization)
    return model
