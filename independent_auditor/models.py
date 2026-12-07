from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(name: str = "efficientnet_b0", pretrained: bool = True, num_classes: int = 7) -> nn.Module:
    normalized = name.lower().replace("-", "_")
    if normalized == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if normalized == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if normalized == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {name}")


def target_layer(model: nn.Module, name: str):
    if name == "efficientnet_b0":
        return model.features[-1]
    if name == "resnet50":
        return model.layer4[-1]
    if name == "convnext_tiny":
        return model.features[-1]
    raise ValueError(f"Unsupported target layer for: {name}")
