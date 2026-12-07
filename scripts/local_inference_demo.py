from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONCEPT_CHECKPOINT = PROJECT_ROOT / "outputs" / "concept_predictor" / "best_concept_predictor.pth"
DIAGNOSIS_CHECKPOINT = PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "best_cbm_diagnosis_head.pth"
CONCEPT_MAPPING = PROJECT_ROOT / "outputs" / "concept_predictor" / "concept_class_mapping.json"
DIAGNOSIS_MAPPING = PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "diagnosis_class_mapping.json"
DEFAULT_IMAGE = PROJECT_ROOT.parent / "Datasets" / "Derm7pt" / "images" / "A1l" / "Aal001.jpg"

CONCEPTS = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]
DIAGNOSIS_NAMES = ["BCC", "Nevus", "Melanoma", "Miscellaneous", "SK"]
EXPECTED_NUM_CLASSES = {
    "pigment_network": 3,
    "streaks": 3,
    "pigmentation": 3,
    "regression_structures": 2,
    "dots_and_globules": 3,
    "blue_whitish_veil": 2,
    "vascular_structures": 3,
}
BOTTLENECK_DIMENSION = sum(EXPECTED_NUM_CLASSES.values())


class SevenConceptResNet18(nn.Module):
    def __init__(self, num_classes: dict[str, int]):
        super().__init__()
        backbone = models.resnet18(weights=None)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad = True

        self.heads = nn.ModuleDict(
            {
                concept: nn.Sequential(
                    nn.Dropout(p=0.25),
                    nn.Linear(feature_dim, num_classes[concept]),
                )
                for concept in CONCEPTS
            }
        )

    def forward(self, images):
        features = self.backbone(images)
        return {concept: self.heads[concept](features) for concept in CONCEPTS}


class DiagnosisHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, output_dim),
        )

    def forward(self, concept_probabilities):
        if concept_probabilities.ndim != 2 or concept_probabilities.shape[1] != BOTTLENECK_DIMENSION:
            raise ValueError(
                "Diagnosis head expects a 2D tensor containing exactly "
                f"{BOTTLENECK_DIMENSION} ordered concept probabilities"
            )
        return self.network(concept_probabilities)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_transforms():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def validate_concept_mapping(mapping, class_names, num_classes):
    if list(mapping) != CONCEPTS:
        raise ValueError("Concept mapping order does not match the frozen checkpoint.")
    if list(class_names) != CONCEPTS:
        raise ValueError("Concept checkpoint order does not match the expected order.")
    if num_classes != EXPECTED_NUM_CLASSES:
        raise ValueError(f"Expected concept dimensions {EXPECTED_NUM_CLASSES}, found {num_classes}.")

    for concept in CONCEPTS:
        labels_by_id = mapping[concept]
        expected_ids = [str(index) for index in range(EXPECTED_NUM_CLASSES[concept])]
        if list(labels_by_id) != expected_ids:
            raise ValueError(f"{concept} mapping IDs are not contiguous and ordered from zero.")
        if class_names[concept] != [labels_by_id[class_id] for class_id in expected_ids]:
            raise ValueError(f"{concept} mapping does not match the concept checkpoint labels.")


def load_concept_model(device):
    checkpoint = torch.load(CONCEPT_CHECKPOINT, map_location="cpu", weights_only=True)
    required = {"model_state_dict", "concepts", "class_names", "num_classes"}
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"Concept checkpoint is missing fields: {sorted(missing)}")
    if checkpoint["concepts"] != CONCEPTS:
        raise ValueError("Concept checkpoint concept order does not match.")

    model = SevenConceptResNet18(num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint["class_names"], checkpoint["num_classes"]


def load_diagnosis_model(device, concept_num_classes, diagnosis_mapping):
    checkpoint = torch.load(DIAGNOSIS_CHECKPOINT, map_location="cpu", weights_only=True)
    required = {
        "model_state_dict",
        "input_dimension",
        "output_dimension",
        "concept_order",
        "concept_num_classes",
        "diagnosis_mapping",
        "prediction_mode",
    }
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"Diagnosis checkpoint is missing fields: {sorted(missing)}")
    if checkpoint["concept_order"] != CONCEPTS:
        raise ValueError("Diagnosis checkpoint concept order does not match.")
    if checkpoint["concept_num_classes"] != concept_num_classes:
        raise ValueError("Diagnosis checkpoint concept dimensions do not match.")
    if checkpoint["input_dimension"] != BOTTLENECK_DIMENSION:
        raise ValueError(
            f"Expected a {BOTTLENECK_DIMENSION}-feature diagnosis input, "
            f"found {checkpoint['input_dimension']}."
        )
    if checkpoint["output_dimension"] != len(DIAGNOSIS_NAMES):
        raise ValueError("Diagnosis checkpoint output dimension does not match the five classes.")
    if checkpoint["diagnosis_mapping"] != diagnosis_mapping:
        raise ValueError("Diagnosis checkpoint mapping does not match diagnosis_class_mapping.json.")

    model = DiagnosisHead(checkpoint["input_dimension"], checkpoint["output_dimension"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model


def build_concept_probability_vector(concept_logits):
    if list(concept_logits) != CONCEPTS:
        raise ValueError("Concept logits are missing heads or are not in the saved concept order.")

    probability_blocks = []
    batch_size = None
    for concept in CONCEPTS:
        logits = concept_logits[concept]
        if logits.ndim != 2 or logits.shape[1] != EXPECTED_NUM_CLASSES[concept]:
            raise ValueError(
                f"{concept} must produce [batch, {EXPECTED_NUM_CLASSES[concept]}] logits; "
                f"received {tuple(logits.shape)}."
            )
        if batch_size is None:
            batch_size = logits.shape[0]
        elif logits.shape[0] != batch_size:
            raise ValueError("Concept heads returned different batch sizes.")

        probabilities = torch.softmax(logits, dim=1)
        if not torch.isfinite(probabilities).all():
            raise ValueError(f"{concept} produced non-finite probabilities.")
        if not torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(probabilities.shape[0], device=probabilities.device),
            atol=1e-5,
        ):
            raise ValueError(f"{concept} probabilities do not sum to one.")
        probability_blocks.append(probabilities)

    features = torch.cat(probability_blocks, dim=1)
    if features.shape[1] != BOTTLENECK_DIMENSION:
        raise ValueError(
            f"Expected {BOTTLENECK_DIMENSION} bottleneck features, got {features.shape[1]}."
        )
    return features


def resolve_device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def predict(image_path: Path, device: torch.device):
    for path in (CONCEPT_CHECKPOINT, DIAGNOSIS_CHECKPOINT, CONCEPT_MAPPING, DIAGNOSIS_MAPPING):
        if not path.is_file():
            raise FileNotFoundError(f"Required model artifact not found: {path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    concept_mapping = load_json(CONCEPT_MAPPING)
    diagnosis_mapping = load_json(DIAGNOSIS_MAPPING)
    concept_model, concept_labels, concept_num_classes = load_concept_model(device)
    validate_concept_mapping(concept_mapping, concept_labels, concept_num_classes)

    expected_diagnosis_mapping = {str(index): name for index, name in enumerate(DIAGNOSIS_NAMES)}
    if diagnosis_mapping != expected_diagnosis_mapping:
        raise ValueError("Diagnosis mapping order does not match the frozen five-class model.")
    diagnosis_model = load_diagnosis_model(device, concept_num_classes, diagnosis_mapping)

    with Image.open(image_path) as source:
        image_tensor = build_transforms()(source.convert("RGB")).unsqueeze(0).to(device)

    with torch.inference_mode():
        concept_logits = concept_model(image_tensor)
        concept_features = build_concept_probability_vector(concept_logits)
        if concept_features.shape != (1, BOTTLENECK_DIMENSION):
            raise ValueError(f"Unexpected bottleneck shape: {tuple(concept_features.shape)}.")

        diagnosis_logits = diagnosis_model(concept_features)
        diagnosis_probabilities = torch.softmax(diagnosis_logits, dim=1)[0]
        if not torch.isfinite(diagnosis_probabilities).all():
            raise ValueError("Diagnosis head produced non-finite probabilities.")

    concept_predictions = {}
    for concept in CONCEPTS:
        block = concept_features[0]
        start = sum(EXPECTED_NUM_CLASSES[name] for name in CONCEPTS[: CONCEPTS.index(concept)])
        concept_block = block[start : start + EXPECTED_NUM_CLASSES[concept]]
        top_index = int(concept_block.argmax().item())
        labels = concept_mapping[concept]
        concept_predictions[concept] = {
            "predicted_label": labels[str(top_index)],
            "probabilities": {
                labels[str(index)]: float(probability.item())
                for index, probability in enumerate(concept_block)
            },
        }
        print(
            f"{concept}: {labels[str(top_index)]} "
            f"({concept_block[top_index].item():.3f})"
        )

    predicted_index = int(diagnosis_probabilities.argmax().item())
    predicted_label = DIAGNOSIS_NAMES[predicted_index]
    print(f"\nDevice: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}")
    print(f"Bottleneck features: {concept_features.shape[1]}")
    print(f"Predicted class: {predicted_label}")
    print("Class probabilities:")
    for class_id, name in enumerate(DIAGNOSIS_NAMES):
        print(f"  {name}: {diagnosis_probabilities[class_id].item():.3f}")

    return {
        "predicted_diagnosis": predicted_label,
        "diagnosis_probabilities": {
            name: float(diagnosis_probabilities[index].item())
            for index, name in enumerate(DIAGNOSIS_NAMES)
        },
        "concept_predictions": concept_predictions,
        "bottleneck_feature_count": int(concept_features.shape[1]),
        "device": str(device),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run local inference using the frozen Derm7pt CBM checkpoints."
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Image file to classify.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device; auto selects CUDA when available.",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Running local inference demo for: {args.image}")
    predict(args.image, device)


if __name__ == "__main__":
    main()

#python .\scripts\local_inference_demo.py --image 'Image_Path' --device cuda
