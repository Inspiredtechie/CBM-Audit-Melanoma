from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import BinaryIO

import torch
from PIL import Image
from torchvision import transforms

from independent_auditor.dataset import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    MEAN,
    STD,
    IMAGE_SIZE,
)
from independent_auditor.models import build_model
from independent_auditor.gradcam import GradCAM
from independent_auditor.models import target_layer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_image(image_file: str | Path | bytes | BinaryIO) -> Image.Image:
    try:
        if isinstance(image_file, (str, Path)):
            source = Path(image_file)
            if not source.is_file():
                raise FileNotFoundError(f"Image file does not exist: {source}")
            image = Image.open(source)
        elif isinstance(image_file, bytes):
            image = Image.open(io.BytesIO(image_file))
        else:
            image = Image.open(image_file)
        rgb = image.convert("RGB")
        rgb.load()
        return rgb
    except (OSError, ValueError) as error:
        raise ValueError("Input is not a readable image.") from error


class IndependentAuditorInference:
    def __init__(self, checkpoint_path: str | Path, device: str | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        config = checkpoint.get("config", {})
        self.architecture = str(config.get("architecture", "efficientnet_b0"))
        self.model_name = f"HAM10000-independent-{self.architecture}"
        self.model = build_model(self.architecture, pretrained=False, num_classes=7)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.preprocessing = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
        self.checkpoint_hash = sha256_file(self.checkpoint_path)
        self.checkpoint_config = config

    def predict(self, image_file: str | Path | bytes | BinaryIO) -> dict:
        image = decode_image(image_file)
        tensor = self.preprocessing(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()
        predicted_id = int(probabilities.argmax().item())
        distribution = {
            CLASS_NAMES[index]: float(probabilities[index].item())
            for index in range(len(CLASS_NAMES))
        }
        return {
            "predicted_class": CLASS_NAMES[predicted_id],
            "predicted_class_name": CLASS_DISPLAY_NAMES[predicted_id],
            "class_probabilities": distribution,
            "model_name": self.model_name,
            "model_version": str(self.checkpoint_config.get("run_id", "unknown")),
            "checkpoint_hash": self.checkpoint_hash,
            "preprocessing_config": {
                "color": "RGB",
                "resize": [IMAGE_SIZE, IMAGE_SIZE],
                "mean": list(MEAN),
                "std": list(STD),
            },
            "inference_device": str(self.device),
            "explanation_available": True,
        }

    def explain(
        self,
        image_file: str | Path | bytes | BinaryIO,
        output_dir: str | Path,
        target_class: int | None = None,
    ) -> dict:
        original = decode_image(image_file)
        tensor = self.preprocessing(original).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)
        layer = target_layer(self.model, self.architecture)
        gradcam = GradCAM(self.model, layer)
        heatmap, resolved_target = gradcam.generate(tensor, target_class)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        original_path = output_dir / "original.png"
        heatmap_path = output_dir / "heatmap.png"
        overlay_path = output_dir / "overlay.png"
        original.save(original_path)
        heatmap_image = Image.fromarray(heatmap, mode="L").resize(original.size)
        heatmap_image.save(heatmap_path)
        heatmap_rgb = Image.new("RGB", original.size)
        from PIL import ImageOps
        heatmap_rgb.paste(ImageOps.colorize(heatmap_image, black="black", white="red"), (0, 0))
        overlay = Image.blend(original.convert("RGB"), heatmap_rgb, alpha=0.45)
        overlay.save(overlay_path)
        return {
            "target_class": resolved_target,
            "target_class_name": CLASS_NAMES[resolved_target],
            "original_path": str(original_path),
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
        }
