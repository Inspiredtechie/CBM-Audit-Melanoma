from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, tensor: torch.Tensor, target_class: int | None = None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        if target_class < 0 or target_class >= logits.shape[1]:
            raise ValueError("target_class is outside the seven-class range.")
        logits[0, target_class].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = (weights * self.activations).sum(dim=1, keepdim=True)
        heatmap = F.relu(heatmap)
        heatmap -= heatmap.min()
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        heatmap = F.interpolate(
            heatmap, size=tensor.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()
        return np.uint8(255 * heatmap), int(target_class)
