"""Inference-time architectures matching the frozen CBM checkpoint state dicts."""
from __future__ import annotations

from collections import OrderedDict

from torch import Tensor, nn
from torchvision import models


class SevenConceptResNet18(nn.Module):
    def __init__(self, concept_dimensions: dict[str, int]) -> None:
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        feature_dimension = self.backbone.fc.in_features
        setattr(self.backbone, "fc", nn.Identity())
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Dropout(p=0.25),
                    nn.Linear(feature_dimension, concept_dimensions[name]),
                )
                for name in concept_dimensions
            }
        )

    def forward(self, images: Tensor) -> OrderedDict[str, Tensor]:
        features = self.backbone(images)
        return OrderedDict(
            (name, head(features)) for name, head in self.heads.items()
        )


class DiagnosisHead(nn.Module):
    def __init__(self, input_dimension: int, output_dimension: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, output_dimension),
        )

    def forward(self, concept_probabilities: Tensor) -> Tensor:
        if concept_probabilities.ndim != 2:
            raise ValueError("Diagnosis head expects a 2D concept-probability tensor.")
        if concept_probabilities.shape[1] != 19:
            raise ValueError("Diagnosis head expects exactly 19 concept probabilities.")
        return self.network(concept_probabilities)
