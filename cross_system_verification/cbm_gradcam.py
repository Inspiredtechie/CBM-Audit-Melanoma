from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter


def cbm_gradcam_overlay(cbm_model, image: Image.Image | bytes | str | Path, target_class: int | None = None) -> tuple[bytes, dict]:
    tensor, metadata = cbm_model.preprocess(image)
    tensor = tensor.unsqueeze(0).to(cbm_model.device)
    tensor.requires_grad_(True)
    activations = {}
    gradients = {}

    def forward_hook(_module, _inputs, output):
        activations["value"] = output

    def backward_hook(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    target = cbm_model.concept_model.backbone.layer4[-1]
    handle_forward = target.register_forward_hook(forward_hook)
    handle_backward = target.register_full_backward_hook(backward_hook)
    try:
        cbm_model.zero_grad if hasattr(cbm_model, "zero_grad") else None
        logits_by_concept = cbm_model.concept_model(tensor)
        blocks = [
            torch.softmax(logits_by_concept[name], dim=1)
            for name in cbm_model.concept_order
        ]
        features = torch.cat(blocks, dim=1)
        diagnosis_logits = cbm_model.diagnosis_head(features)
        resolved = int(diagnosis_logits.argmax(dim=1).item()) if target_class is None else target_class
        if resolved < 0 or resolved >= diagnosis_logits.shape[1]:
            raise ValueError("CBM target class is outside the five-class range.")
        diagnosis_logits[0, resolved].backward()
        weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
        heatmap = F.relu((weights * activations["value"]).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(heatmap, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        heatmap = heatmap.detach().cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        heatmap_image = Image.fromarray(np.uint8(255 * heatmap), mode="L")
        rgb = image.convert("RGB") if isinstance(image, Image.Image) else Image.open(io.BytesIO(image)).convert("RGB") if isinstance(image, bytes) else Image.open(image).convert("RGB")
        heatmap_image = heatmap_image.resize(rgb.size)
        red = Image.new("RGB", rgb.size, (255, 0, 0))
        mask = heatmap_image.filter(ImageFilter.GaussianBlur(radius=max(1, rgb.width // 224)))
        overlay = Image.blend(rgb, red, 0.0)
        overlay = Image.composite(red, rgb, mask.point(lambda value: int(value * 0.45)))
        output = io.BytesIO()
        overlay.save(output, format="PNG")
        return output.getvalue(), {
            "target_class": resolved,
            "target_class_name": cbm_model.diagnosis_order[resolved],
            "input_metadata": metadata,
        }
    finally:
        handle_forward.remove()
        handle_backward.remove()
