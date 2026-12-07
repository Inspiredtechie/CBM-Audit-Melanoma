"""Stable, standalone inference API for the frozen Derm7pt CBM."""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from .model import DiagnosisHead, SevenConceptResNet18

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_DIR / "inference_config.json"
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


@dataclass(frozen=True)
class InferenceResult:
    model: dict
    input: dict
    preprocessing: dict
    concepts: dict[str, Prediction]
    diagnosis: Prediction
    concept_probability_vector: list[float]

    def to_dict(self) -> dict:
        result = asdict(self)
        result["confidence_interpretation"] = (
            "Maximum softmax probability; not calibrated or a clinical risk estimate."
        )
        return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(device: str | torch.device) -> torch.device:
    requested = str(device)
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(requested)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("Device must be 'auto', 'cpu', or 'cuda'.")
    return resolved


def _validate_config(config: dict) -> tuple[list[str], dict[str, int], list[str]]:
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported inference configuration schema version.")
    architecture = config["architecture"]
    concepts = config["concept_order"]
    dimensions = architecture["concept_probability_dimensions"]
    diagnosis_names = config["diagnosis_order"]
    if len(concepts) != 7 or set(concepts) != set(dimensions):
        raise ValueError("Configuration must define the seven ordered concept heads.")
    if any(dimensions[name] != len(config["concept_mappings"][name]) for name in concepts):
        raise ValueError("Concept dimensions do not match the saved label mappings.")
    if sum(dimensions[name] for name in concepts) != 19:
        raise ValueError("Concept probability dimensions must total 19.")
    if len(diagnosis_names) != 5 or architecture["diagnosis_class_count"] != 5:
        raise ValueError("Configuration must preserve the frozen five-class diagnosis.")
    for concept in concepts:
        mapping = config["concept_mappings"][concept]
        if list(mapping) != [str(class_id) for class_id in range(dimensions[concept])]:
            raise ValueError(f"Concept mapping IDs are not contiguous for {concept}.")
    if list(config["checkpoints"]) != ["concept_predictor", "diagnosis_head"]:
        raise ValueError("Configuration must bind both frozen CBM checkpoints.")
    return concepts, {name: int(dimensions[name]) for name in concepts}, diagnosis_names


def _resolve_checkpoint(config_path: Path, entry: dict) -> Path:
    relative_path = Path(entry["path"])
    if relative_path.is_absolute():
        raise ValueError("Checkpoint paths in inference config must be relative.")
    config_directory = config_path.resolve().parent
    checkpoint_path = (config_directory / relative_path).resolve()
    if not checkpoint_path.is_relative_to(config_directory):
        raise ValueError("Checkpoint paths must remain inside the inference package.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Frozen checkpoint not found: {checkpoint_path}")
    expected_hash = entry["sha256"]
    actual_hash = sha256_file(checkpoint_path)
    if actual_hash != expected_hash:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {entry['path']}: "
            f"expected {expected_hash}, found {actual_hash}."
        )
    return checkpoint_path


class CBMInference:
    """Load the selected CBM once, then call ``predict`` for each image."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.config_path = Path(config_path or DEFAULT_CONFIG).resolve()
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Inference config not found: {self.config_path}")
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        (
            self.concept_order,
            self.concept_dimensions,
            self.diagnosis_order,
        ) = _validate_config(self.config)
        self.device = resolve_device(device)
        checkpoints = self.config["checkpoints"]
        concept_path = _resolve_checkpoint(
            self.config_path, checkpoints["concept_predictor"]
        )
        diagnosis_path = _resolve_checkpoint(
            self.config_path, checkpoints["diagnosis_head"]
        )
        concept_checkpoint = torch.load(
            concept_path, map_location="cpu", weights_only=True
        )
        diagnosis_checkpoint = torch.load(
            diagnosis_path, map_location="cpu", weights_only=True
        )
        self._validate_checkpoint_metadata(
            concept_checkpoint, diagnosis_checkpoint, checkpoints
        )
        self.concept_model = SevenConceptResNet18(self.concept_dimensions)
        self.concept_model.load_state_dict(
            concept_checkpoint["model_state_dict"], strict=True
        )
        self.diagnosis_head = DiagnosisHead(19, len(self.diagnosis_order))
        self.diagnosis_head.load_state_dict(
            diagnosis_checkpoint["model_state_dict"], strict=True
        )
        self.concept_model.to(self.device).eval()
        self.diagnosis_head.to(self.device).eval()
        preprocessing = self.config["preprocessing"]
        self.transform = transforms.Compose(
            [
                transforms.Resize(tuple(preprocessing["resize"])),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=preprocessing["normalization_mean"],
                    std=preprocessing["normalization_std"],
                ),
            ]
        )
        self._concept_checkpoint_path = concept_path
        self._diagnosis_checkpoint_path = diagnosis_path

    def _validate_checkpoint_metadata(
        self,
        concept_checkpoint: dict,
        diagnosis_checkpoint: dict,
        checkpoint_config: dict,
    ) -> None:
        expected_names = {
            concept: [
                self.config["concept_mappings"][concept][str(class_id)]
                for class_id in range(self.concept_dimensions[concept])
            ]
            for concept in self.concept_order
        }
        if concept_checkpoint.get("concepts") != self.concept_order:
            raise ValueError("Concept checkpoint head order differs from inference config.")
        if concept_checkpoint.get("num_classes") != self.concept_dimensions:
            raise ValueError("Concept checkpoint dimensions differ from inference config.")
        if concept_checkpoint.get("class_names") != expected_names:
            raise ValueError("Concept checkpoint label mappings differ from inference config.")
        if concept_checkpoint.get("image_size") != self.config["preprocessing"]["resize"][0]:
            raise ValueError("Concept checkpoint input resolution differs from inference config.")
        concept_hash = checkpoint_config["concept_predictor"]["sha256"]
        if checkpoint_config["diagnosis_head"]["concept_predictor_sha256"] != concept_hash:
            raise ValueError("Inference config does not bind the diagnosis head to the concept checkpoint.")
        if diagnosis_checkpoint.get("concept_checkpoint_sha256") != concept_hash:
            raise ValueError("Diagnosis checkpoint was trained against a different concept checkpoint.")
        if diagnosis_checkpoint.get("concept_order") != self.concept_order:
            raise ValueError("Diagnosis checkpoint concept order differs from inference config.")
        if diagnosis_checkpoint.get("concept_num_classes") != self.concept_dimensions:
            raise ValueError("Diagnosis checkpoint concept dimensions differ from inference config.")
        if diagnosis_checkpoint.get("diagnosis_class_order") != self.diagnosis_order:
            raise ValueError("Diagnosis checkpoint classes differ from inference config.")
        if diagnosis_checkpoint.get("architecture") != [19, 128, 5]:
            raise ValueError("Diagnosis checkpoint architecture is not 19 -> 128 -> 5.")

    def preprocess(
        self,
        image: Image.Image | str | Path | bytes,
        *,
        filename: str | None = None,
    ) -> tuple[torch.Tensor, dict]:
        rgb_image, metadata = self._decode_image(image, filename=filename)
        tensor = self.transform(rgb_image)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Image preprocessing did not produce a tensor.")
        if tensor.shape != (3, 224, 224):
            raise ValueError(f"Preprocessing returned unexpected tensor shape {tensor.shape}.")
        return tensor, metadata

    def _decode_image(
        self,
        image: Image.Image | str | Path | bytes,
        *,
        filename: str | None,
    ) -> tuple[Image.Image, dict]:
        if isinstance(image, Image.Image):
            width, height = image.size
            image_format = image.format or "PIL"
            if image.format and image.format not in SUPPORTED_FORMATS:
                raise ValueError("Unsupported image format. Use JPEG, PNG, or WebP.")
            rgb_image = image.convert("RGB")
            source_name = filename or "in-memory-image"
        else:
            source_path = None
            if isinstance(image, (str, Path)):
                source_path = Path(image)
                if not source_path.is_file():
                    raise FileNotFoundError(f"Image file not found: {source_path}")
                if source_path.stat().st_size > self.config["preprocessing"]["maximum_encoded_bytes"]:
                    raise ValueError("Image exceeds the 20 MB encoded-size limit.")
                source_name = source_path.name
                raw_image = source_path.read_bytes()
            elif isinstance(image, bytes):
                raw_image = image
                source_name = filename or "in-memory-image"
                if len(raw_image) > self.config["preprocessing"]["maximum_encoded_bytes"]:
                    raise ValueError("Image exceeds the 20 MB encoded-size limit.")
            else:
                raise TypeError("Image must be a filesystem path, bytes, or decoded PIL image.")
            if filename and Path(filename).suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError("Unsupported image format. Use JPEG, PNG, or WebP.")
            if source_path and source_path.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError("Unsupported image format. Use JPEG, PNG, or WebP.")
            try:
                with Image.open(io.BytesIO(raw_image)) as source:
                    image_format = source.format or ""
                    width, height = source.size
                    self._validate_dimensions(width, height)
                    if image_format not in SUPPORTED_FORMATS:
                        raise ValueError("Unsupported image format. Use JPEG, PNG, or WebP.")
                    source.verify()
                with Image.open(io.BytesIO(raw_image)) as source:
                    rgb_image = source.convert("RGB")
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
                raise ValueError(f"Image could not be decoded: {error}") from error
        self._validate_dimensions(width, height)
        return rgb_image, {
            "filename": Path(source_name).name,
            "format": image_format,
            "original_size": [int(width), int(height)],
            "color_mode": "RGB",
        }

    def _validate_dimensions(self, width: int, height: int) -> None:
        preprocessing = self.config["preprocessing"]
        if width < preprocessing["minimum_image_side"] or height < preprocessing["minimum_image_side"]:
            raise ValueError("Image width and height must each be at least 64 pixels.")
        if width > preprocessing["maximum_image_side"] or height > preprocessing["maximum_image_side"]:
            raise ValueError("Image width and height must each be no more than 12,000 pixels.")
        if width * height > preprocessing["maximum_image_pixels"]:
            raise ValueError("Image exceeds the 40 megapixel safety limit.")

    def predict(
        self,
        image: Image.Image | str | Path | bytes,
        *,
        filename: str | None = None,
        modality: str = "dermoscopic",
    ) -> InferenceResult:
        if modality != "dermoscopic":
            raise ValueError("This CBM supports dermoscopic images only.")
        tensor, input_metadata = self.preprocess(image, filename=filename)
        input_tensor = tensor.unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits_by_concept = self.concept_model(input_tensor)
            if list(logits_by_concept) != self.concept_order:
                raise ValueError("Concept model returned heads in an unexpected order.")
            probability_blocks = [
                torch.softmax(logits_by_concept[name], dim=1)
                for name in self.concept_order
            ]
            features = torch.cat(probability_blocks, dim=1)
            if features.shape != (1, 19):
                raise ValueError("Concept model did not produce the 19D bottleneck.")
            diagnosis_probabilities = torch.softmax(
                self.diagnosis_head(features), dim=1
            )[0]
            blocks = [block[0] for block in probability_blocks]
        concepts = {}
        vector = []
        for name, probabilities in zip(self.concept_order, blocks):
            self._validate_probabilities(probabilities)
            values = probabilities.cpu().tolist()
            mapping = self.config["concept_mappings"][name]
            named_probabilities = {
                mapping[str(class_id)]: float(values[class_id])
                for class_id in range(self.concept_dimensions[name])
            }
            prediction = int(probabilities.argmax().item())
            predicted_name = mapping[str(prediction)]
            concepts[name] = Prediction(
                predicted_class=predicted_name,
                confidence=float(values[prediction]),
                probabilities=named_probabilities,
            )
            vector.extend(float(value) for value in values)
        self._validate_probabilities(diagnosis_probabilities)
        diagnosis_values = diagnosis_probabilities.cpu().tolist()
        diagnosis_named = {
            name: float(diagnosis_values[index])
            for index, name in enumerate(self.diagnosis_order)
        }
        diagnosis_index = int(diagnosis_probabilities.argmax().item())
        preprocessing_info = {
            "color_mode": self.config["preprocessing"]["color_mode"],
            "resize": list(self.config["preprocessing"]["resize"]),
            "normalization_mean": list(
                self.config["preprocessing"]["normalization_mean"]
            ),
            "normalization_std": list(
                self.config["preprocessing"]["normalization_std"]
            ),
        }
        checkpoint_config = self.config["checkpoints"]
        return InferenceResult(
            model={
                "model_version": self.config["model_version"],
                "architecture": self.config["architecture"],
                "concept_checkpoint": checkpoint_config["concept_predictor"]["path"],
                "concept_checkpoint_sha256": checkpoint_config["concept_predictor"]["sha256"],
                "diagnosis_checkpoint": checkpoint_config["diagnosis_head"]["path"],
                "diagnosis_checkpoint_sha256": checkpoint_config["diagnosis_head"]["sha256"],
                "device": str(self.device),
            },
            input={
                **input_metadata,
                "modality": modality,
                "preprocessed_size": list(self.config["preprocessing"]["resize"]),
            },
            preprocessing=preprocessing_info,
            concepts=concepts,
            diagnosis=Prediction(
                predicted_class=self.diagnosis_order[diagnosis_index],
                confidence=float(diagnosis_values[diagnosis_index]),
                probabilities=diagnosis_named,
            ),
            concept_probability_vector=vector,
        )

    @staticmethod
    def _validate_probabilities(probabilities: torch.Tensor) -> None:
        if not torch.isfinite(probabilities).all():
            raise ValueError("Model produced NaN or infinite probabilities.")
        if torch.any(probabilities < 0) or torch.any(probabilities > 1):
            raise ValueError("Model probabilities are outside [0,1].")
        if not torch.isclose(
            probabilities.sum(),
            torch.tensor(1.0, device=probabilities.device),
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("Model probabilities do not sum to one.")
