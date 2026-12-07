"""Run one local image through a versioned CBM and independent auditor."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as tv_functional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import run_research_system_v1 as system

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_DIMENSION = 12_000


@dataclass
class LoadedRun:
    run_dir: Path
    config: dict
    report: dict
    concept_mapping: dict
    concept_num_classes: dict[str, int]
    concept_model: torch.nn.Module
    head: torch.nn.Module
    baseline_model: torch.nn.Module
    auditor_model: torch.nn.Module
    train_concept_targets: np.ndarray
    concept_models: tuple[torch.nn.Module, ...] = ()
    deployment_mode: str = "single_checkpoint"


def decode_image_upload(file_name: str, image_bytes: bytes) -> tuple[Image.Image, dict]:
    suffix = Path(file_name).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Unsupported image format. Upload a JPEG, PNG, or WebP image.")
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds the 20 MB upload limit.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            image_format = source.format
            width, height = source.size
            if image_format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Unsupported image format. Upload a JPEG, PNG, or WebP image.")
            if width < 64 or height < 64:
                raise ValueError("Image dimensions must be at least 64 by 64 pixels.")
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ValueError("Image dimensions exceed the 12,000 pixel limit.")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds the 40 megapixel safety limit.")
            source.verify()
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = source.convert("RGB")
    except (Image.UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"Image could not be decoded safely: {error}") from error
    return image, {
        "filename": Path(file_name).name,
        "format": image_format,
        "original_size": [width, height],
        "preprocessed_size": [system.IMAGE_SIZE, system.IMAGE_SIZE],
        "color_mode": "RGB",
        "normalization": "ImageNet mean and standard deviation",
        "modality": "unspecified",
    }

def create_output_dir(path: Path | None) -> Path:
    if path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        path = (
            system.PROJECT_ROOT
            / "outputs"
            / "research_system_v1"
            / f"inference_{stamp}"
        )
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite inference output: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def load_run(
    run_dir: Path,
    device: torch.device,
    auditor_checkpoint_path: Path | None = None,
):
    if auditor_checkpoint_path is not None:
        auditor_checkpoint_path = auditor_checkpoint_path.resolve()
    config_path = run_dir / "experiment_config.json"
    report_path = run_dir / "validation_report.json"
    head_path = run_dir / "aligned_diagnosis_head.pth"
    for path in (config_path, report_path, head_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required versioned-run artifact missing: {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    concept_mapping = config["class_mappings"]["concepts"]
    concept_num_classes = {
        concept: len(concept_mapping[concept]) for concept in system.CONCEPTS
    }
    auditor_override = (
        auditor_checkpoint_path is not None
        and auditor_checkpoint_path.resolve()
        != system.AUDITOR_CHECKPOINT_PATH.resolve()
    )
    run_concept_checkpoint = config.get("artifacts", {}).get("concept_checkpoint")
    concept_checkpoint_path = (
        (run_dir / run_concept_checkpoint).resolve()
        if run_concept_checkpoint
        else None
    )
    if concept_checkpoint_path is not None:
        expected_concept_hash = config["checkpoints"]["concept_predictor"]["sha256"]
        if not concept_checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Run-selected concept checkpoint not found: {concept_checkpoint_path}"
            )
        if system.sha256_file(concept_checkpoint_path) != expected_concept_hash:
            raise ValueError("Run-selected concept checkpoint hash differs from config.")
    if auditor_override:
        selected_auditor_hash = system.sha256_file(auditor_checkpoint_path)
        metadata_path = auditor_checkpoint_path.parent / "run_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Selected auditor run metadata not found: {metadata_path}"
            )
        selected_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        recorded_hash = selected_metadata.get("candidate", {}).get(
            "checkpoint_sha256"
        )
        if recorded_hash != selected_auditor_hash:
            raise ValueError(
                "Selected auditor checkpoint hash does not match its run metadata."
            )
    concept_model, baseline_model, auditor_model, checkpoints = (
        system.load_frozen_models(
            concept_mapping,
            concept_num_classes,
            device,
            auditor_checkpoint_path=auditor_checkpoint_path,
            concept_checkpoint_path=concept_checkpoint_path,
        )
    )
    expected_hashes = {
        "concept_predictor": checkpoints["concept_predictor"]["sha256"],
        "image_only_baseline": checkpoints["image_only_baseline"]["sha256"],
        "independent_auditor": checkpoints["independent_auditor"]["sha256"],
    }
    saved_hashes = {
        name: config["checkpoints"][name]["sha256"] for name in expected_hashes
    }
    expected_fixed_hashes = {
        name: expected_hashes[name]
        for name in ("concept_predictor", "image_only_baseline")
    }
    saved_fixed_hashes = {
        name: saved_hashes[name]
        for name in ("concept_predictor", "image_only_baseline")
    }
    if expected_fixed_hashes != saved_fixed_hashes:
        raise ValueError("Frozen model checkpoints differ from the versioned run.")
    if not auditor_override and expected_hashes["independent_auditor"] != saved_hashes[
        "independent_auditor"
    ]:
        raise ValueError("Frozen auditor checkpoint differs from the versioned run.")
    if auditor_override:
        config["checkpoints"]["independent_auditor"] = checkpoints[
            "independent_auditor"
        ]
        config["selected_auditor_checkpoint"] = checkpoints["independent_auditor"]
        config["auditor_checkpoint_override"] = True
    head_checkpoint = torch.load(head_path, map_location="cpu", weights_only=True)
    deployment_mode = config.get("deployment_mode", "single_checkpoint")
    if head_checkpoint.get("concept_order") != system.CONCEPTS:
        raise ValueError("Diagnosis checkpoint concept order is incompatible.")
    if head_checkpoint.get("diagnosis_class_order") != system.CLASS_NAMES:
        raise ValueError("Diagnosis checkpoint class order is incompatible.")
    if (
        deployment_mode == "single_checkpoint"
        and head_checkpoint.get("concept_checkpoint_sha256")
        != checkpoints["concept_predictor"]["sha256"]
    ):
        raise ValueError("Diagnosis head was trained against a different concept checkpoint.")
    concept_models = (concept_model,)
    if deployment_mode == "cross_fitted_fold_ensemble":
        fold_entries = config.get("concept_fold_checkpoints", [])
        if len(fold_entries) != config.get("fold_count"):
            raise ValueError("Cross-fitted run has an incomplete concept-fold manifest.")
        fold_hashes = []
        loaded_fold_models = []
        for entry in fold_entries:
            fold_path = run_dir / entry["path"]
            if not fold_path.is_file():
                raise FileNotFoundError(
                    f"Required concept-fold checkpoint not found: {fold_path}"
                )
            actual_hash = system.sha256_file(fold_path)
            if actual_hash != entry["sha256"]:
                raise ValueError(f"Concept-fold checkpoint hash mismatch: {fold_path}")
            fold_checkpoint = torch.load(
                fold_path, map_location="cpu", weights_only=True
            )
            if (
                fold_checkpoint.get("concept_order") != system.CONCEPTS
                or fold_checkpoint.get("concept_num_classes") != concept_num_classes
                or fold_checkpoint.get("concept_mapping") != concept_mapping
            ):
                raise ValueError(f"Concept-fold mappings are incompatible: {fold_path}")
            fold_model = system.cbm.SevenConceptResNet18(
                concept_num_classes, pretrained=False
            ).to(device)
            fold_model.load_state_dict(fold_checkpoint["model_state_dict"], strict=True)
            fold_model.eval()
            loaded_fold_models.append(fold_model)
            fold_hashes.append(actual_hash)
        if head_checkpoint.get("concept_fold_checkpoint_hashes") != fold_hashes:
            raise ValueError("Diagnosis head and concept-fold checkpoint hashes differ.")
        concept_models = tuple(loaded_fold_models)
        concept_model = concept_models[0]
    elif deployment_mode != "single_checkpoint":
        raise ValueError(f"Unsupported versioned deployment mode: {deployment_mode}")
    head = system.cbm.DiagnosisHead(19, len(system.CLASS_NAMES)).to(device)
    head.load_state_dict(head_checkpoint["model_state_dict"], strict=True)
    head.eval()
    feature_archive_path = run_dir / "train_validation_features.npz"
    if not feature_archive_path.is_file():
        raise FileNotFoundError(
            f"Required versioned-run artifact missing: {feature_archive_path}"
        )
    with np.load(feature_archive_path, allow_pickle=False) as archive:
        if list(archive["concepts"]) != system.CONCEPTS:
            raise ValueError("Feature archive concept order is incompatible.")
        train_concept_targets = archive["train_concept_targets"].copy()
    if train_concept_targets.ndim != 2 or train_concept_targets.shape[1] != len(system.CONCEPTS):
        raise ValueError("Training concept targets have an incompatible shape.")
    return LoadedRun(
        run_dir=run_dir,
        config=config,
        report=report,
        concept_mapping=concept_mapping,
        concept_num_classes=concept_num_classes,
        concept_model=concept_model,
        head=head,
        baseline_model=baseline_model,
        auditor_model=auditor_model,
        train_concept_targets=train_concept_targets,
        concept_models=concept_models,
        deployment_mode=deployment_mode,
    )


def gradcam_overlay(
    concept_models: tuple[torch.nn.Module, ...],
    head: torch.nn.Module,
    image: Image.Image,
    image_tensor: torch.Tensor,
    target_class: int,
) -> bytes:
    if not concept_models:
        raise ValueError("Grad-CAM requires at least one concept model.")
    activations = []
    hooks = []
    try:
        for concept_model in concept_models:
            def capture(_module, _inputs, output):
                output.retain_grad()
                activations.append(output)

            hooks.append(
                concept_model.backbone.layer4[-1].register_forward_hook(capture)
            )
        scores = []
        for concept_model in concept_models:
            concept_logits = concept_model(image_tensor)
            features = torch.cat(
                [
                    torch.softmax(concept_logits[name], dim=1)
                    for name in system.CONCEPTS
                ],
                dim=1,
            )
            logits = head(features)
            if len(concept_models) == 1:
                scores.append(logits[0, target_class])
            else:
                scores.append(torch.softmax(logits, dim=1)[0, target_class])
        score = torch.stack(scores).mean()
        gradients = torch.autograd.grad(score, activations)
    finally:
        for hook in hooks:
            hook.remove()
    cams = []
    for activation, gradient in zip(activations, gradients):
        weights = gradient.detach().mean(dim=(2, 3), keepdim=True)
        cam = torch.relu(
            (weights * activation.detach()).sum(dim=1, keepdim=True)
        )
        cam = torch.nn.functional.interpolate(
            cam,
            size=(system.IMAGE_SIZE, system.IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        maximum = float(cam.max())
        if maximum > 0:
            cam = cam / maximum
        cams.append(cam)
    cam = torch.stack(cams).mean(dim=0).cpu().numpy()

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5, 5))
    axis.imshow(image.resize((system.IMAGE_SIZE, system.IMAGE_SIZE)))
    axis.imshow(cam, cmap="jet", alpha=0.38, vmin=0, vmax=1)
    axis.set_title("Diagnosis-target Grad-CAM sensitivity; not a lesion mask")
    axis.axis("off")
    figure.tight_layout()
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=140)
    plt.close(figure)
    return output.getvalue()


def run_image_inference(
    image: Image.Image,
    loaded: LoadedRun,
    device: torch.device,
    *,
    image_status: dict | None = None,
    include_gradcam: bool = True,
) -> tuple[dict, bytes | None]:
    if not isinstance(image, Image.Image):
        raise TypeError("Inference input must be a decoded PIL image.")
    modality = (image_status or {}).get("modality", "unspecified")
    if modality != "dermoscopic":
        raise ValueError(
            "This model is configured for dermoscopic images only. "
            "Confirm dermoscopic modality before inference; clinical photographs "
            "are unsupported."
        )
    width, height = image.size
    if width < 64 or height < 64 or width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValueError("Image dimensions must be between 64 and 12,000 pixels.")
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError("Image exceeds the 40 megapixel safety limit.")

    image = image.convert("RGB")
    image_tensor = system.eval_transform()(image).unsqueeze(0).to(device)
    concept_model = loaded.concept_model
    head = loaded.head
    baseline_model = loaded.baseline_model
    auditor_model = loaded.auditor_model
    concept_num_classes = loaded.concept_num_classes
    concept_mapping = loaded.concept_mapping
    report = loaded.report
    for model in (concept_model, head, baseline_model, auditor_model):
        if model is not None:
            model.eval()
    concept_models = loaded.concept_models or (concept_model,)
    for model in concept_models:
        model.eval()
    with torch.inference_mode():
        branch_features = []
        branch_cbm_probabilities = []
        for model in concept_models:
            concept_logits = model(image_tensor)
            if list(concept_logits) != system.CONCEPTS:
                raise ValueError("Concept heads are not in the frozen order.")
            blocks = [
                torch.softmax(concept_logits[name], dim=1)
                for name in system.CONCEPTS
            ]
            branch_tensor = torch.cat(blocks, dim=1)
            branch_features.append(branch_tensor)
            branch_cbm_probabilities.append(
                torch.softmax(head(branch_tensor), dim=1)[0]
            )
        features_tensor = torch.stack(branch_features).mean(dim=0)
        features = features_tensor.cpu().numpy().astype(np.float32)
        system.validate_feature_matrix(features, concept_num_classes, expected_rows=1)
        cbm_probabilities = (
            torch.stack(branch_cbm_probabilities).mean(dim=0).cpu().numpy()
        )
        branch_features_numpy = [
            values.cpu().numpy().astype(np.float32) for values in branch_features
        ]
        baseline_probabilities = torch.softmax(baseline_model(image_tensor), dim=1)[0].cpu().numpy()
        auditor_probabilities = torch.softmax(auditor_model(image_tensor), dim=1)[0].cpu().numpy()
    for name, probabilities in (
        ("CBM", cbm_probabilities),
        ("baseline", baseline_probabilities),
        ("auditor", auditor_probabilities),
    ):
        if not np.isfinite(probabilities).all() or not np.isclose(
            probabilities.sum(), 1.0, atol=1e-5
        ):
            raise ValueError(f"{name} inference produced invalid probabilities.")

    confidence_thresholds = report["confidence_thresholds"]
    stability_thresholds = report["stability_thresholds"]
    class_weaknesses = report["auditor_comparison"][
        "validation_class_recall_below_0_50"
    ]
    flags = []
    cbm_class = int(cbm_probabilities.argmax())
    auditor_class = int(auditor_probabilities.argmax())
    baseline_class = int(baseline_probabilities.argmax())
    if cbm_class != auditor_class:
        flags.append({"code": "model_disagreement", "reason": "CBM and auditor predictions differ."})
    if cbm_probabilities.max() <= confidence_thresholds["cbm"]:
        flags.append({"code": "low_cbm_confidence", "reason": "Below the training-derived confidence reference."})
    alternate_auditor = bool(loaded.config.get("auditor_checkpoint_override"))
    if (
        not alternate_auditor
        and auditor_probabilities.max() <= confidence_thresholds["auditor"]
    ):
        flags.append({"code": "low_auditor_confidence", "reason": "Below the training-derived confidence reference."})
    if cbm_class in class_weaknesses["cbm"]:
        flags.append({"code": "known_cbm_validation_class_weakness", "class": system.CLASS_NAMES[cbm_class]})
    if not alternate_auditor and auditor_class in class_weaknesses["auditor"]:
        flags.append({"code": "known_auditor_validation_class_weakness", "class": system.CLASS_NAMES[auditor_class]})
    if baseline_class in class_weaknesses["baseline"]:
        flags.append({"code": "known_baseline_validation_class_weakness", "class": system.CLASS_NAMES[baseline_class]})

    concept_results = {}
    offset = 0
    intervention_results = {}
    intervention_sensitivity = {}
    saved_intervention_thresholds = report["intervention_sensitivity_thresholds"]
    for position, concept in enumerate(system.CONCEPTS):
        width = concept_num_classes[concept]
        block = features[0, offset : offset + width]
        predicted_id = int(block.argmax())
        predicted_name = concept_mapping[concept][str(predicted_id)]
        support = confidence_thresholds["concept_training_support"][concept][predicted_name]
        concept_confidence_threshold = confidence_thresholds["concept"][concept]
        low_concept_confidence = block.max() <= concept_confidence_threshold
        concept_results[concept] = {
            "predicted_label": predicted_name,
            "max_probability": float(block.max()),
            "confidence_status": (
                "LOW_HEURISTIC_CONFIDENCE"
                if low_concept_confidence
                else "ABOVE_TRAINING_REFERENCE"
            ),
            "confidence_threshold": float(concept_confidence_threshold),
            "probabilities": {
                concept_mapping[concept][str(class_id)]: float(block[class_id])
                for class_id in range(width)
            },
            "training_support_for_predicted_category": int(support),
        }
        if low_concept_confidence:
            flags.append({"code": "low_concept_confidence", "concept": concept})
        if support < 10:
            flags.append({"code": "low_training_support_for_predicted_concept", "concept": concept})
        observed = loaded.train_concept_targets[:, position]
        observed = observed[observed >= 0]
        prior = np.bincount(observed, minlength=width).astype(np.float32)
        prior /= prior.sum()
        effects = {}
        intervention_details = {}
        for replacement_name, replacement in (
            ("uniform", np.full(width, 1.0 / width, dtype=np.float32)),
            ("training_label_prior", prior),
        ):
            branch_changed_probabilities = []
            for branch in branch_features_numpy:
                changed = branch.copy()
                changed[:, offset : offset + width] = replacement
                branch_changed_probabilities.append(
                    system.diagnosis_probabilities(head, changed, device)[0]
                )
            changed_probabilities = np.mean(
                branch_changed_probabilities, axis=0
            ).astype(np.float32)
            class_probability_changes = changed_probabilities - cbm_probabilities
            maximum_change = float(np.max(np.abs(class_probability_changes)))
            effects[replacement_name] = maximum_change
            intervention_details[replacement_name] = {
                "replacement_probabilities": {
                    concept_mapping[concept][str(class_id)]: float(replacement[class_id])
                    for class_id in range(width)
                },
                "primary_class_probability_after": float(
                    changed_probabilities[cbm_class]
                ),
                "primary_class_probability_change": float(
                    class_probability_changes[cbm_class]
                ),
                "maximum_absolute_class_probability_change": maximum_change,
                "predicted_class_after": system.CLASS_NAMES[
                    int(changed_probabilities.argmax())
                ],
            }
        intervention_results[concept] = effects
        intervention_sensitivity[concept] = intervention_details
        threshold = saved_intervention_thresholds[concept]["high_sensitivity_threshold"]
        if max(effects.values()) >= threshold:
            flags.append(
                {
                    "code": "high_concept_intervention_sensitivity",
                    "concept": concept,
                    "threshold": float(threshold),
                }
            )
        offset += width

    transformed = (
        torch.flip(image_tensor, dims=(-1,)),
        tv_functional.rotate(image_tensor, 5.0, fill=0.0),
        tv_functional.rotate(image_tensor, -5.0, fill=0.0),
    )
    cbm_stability = 0.0
    auditor_stability = 0.0
    with torch.inference_mode():
        for changed_image in transformed:
            changed_branch_probabilities = []
            for model in concept_models:
                changed_logits = model(changed_image)
                changed_features = torch.cat(
                    [
                        torch.softmax(changed_logits[name], dim=1)
                        for name in system.CONCEPTS
                    ],
                    dim=1,
                )
                changed_branch_probabilities.append(
                    torch.softmax(head(changed_features), dim=1)[0]
                )
            changed_cbm = (
                torch.stack(changed_branch_probabilities).mean(dim=0).cpu().numpy()
            )
            changed_auditor = torch.softmax(auditor_model(changed_image), dim=1)[0].cpu().numpy()
            cbm_stability = max(
                cbm_stability, float(np.max(np.abs(changed_cbm - cbm_probabilities)))
            )
            auditor_stability = max(
                auditor_stability,
                float(np.max(np.abs(changed_auditor - auditor_probabilities))),
            )
    if cbm_stability >= stability_thresholds["cbm"]:
        flags.append({"code": "cbm_perturbation_instability"})
    if not alternate_auditor and auditor_stability >= stability_thresholds["auditor"]:
        flags.append({"code": "auditor_perturbation_instability"})

    disagreement = cbm_class != auditor_class
    low_confidence = any(
        flag["code"] in {
            "low_cbm_confidence",
            "low_auditor_confidence",
            "low_concept_confidence",
        }
        for flag in flags
    )
    audit_status = (
        "DISAGREEMENT"
        if disagreement
        else "LOW_CONFIDENCE"
        if low_confidence
        else "AGREEMENT"
    )
    probability_differences = np.abs(cbm_probabilities - auditor_probabilities)
    record = {
        "run_directory": str(loaded.run_dir),
        "model_artifacts": {
            "versioned_run": loaded.run_dir.name,
            "frozen_checkpoints": loaded.config["checkpoints"],
            "auditor_checkpoint_override": bool(
                loaded.config.get("auditor_checkpoint_override")
            ),
            "concept_fold_checkpoints": loaded.config.get(
                "concept_fold_checkpoints", []
            ),
            "diagnosis_head": {
                "path": str(
                    (loaded.run_dir / "aligned_diagnosis_head.pth").relative_to(
                        system.PROJECT_ROOT
                    )
                ),
                "sha256": system.sha256_file(
                    loaded.run_dir / "aligned_diagnosis_head.pth"
                ),
            },
        },
        "case_id": (image_status or {}).get("case_id"),
        "ground_truth": None,
        "input": image_status or {
            "original_size": [width, height],
            "preprocessed_size": [system.IMAGE_SIZE, system.IMAGE_SIZE],
            "color_mode": "RGB",
            "normalization": "ImageNet mean and standard deviation",
            "modality": modality,
        },
        "primary_result": {
            "model": "five-class concept bottleneck model",
            "predicted_class": system.CLASS_NAMES[cbm_class],
            "probability": float(cbm_probabilities[cbm_class]),
            "entropy_nats": float(
                -np.sum(cbm_probabilities * np.log(np.clip(cbm_probabilities, 1e-12, 1)))
            ),
        },
        "research_only_notice": (
            "Experimental model estimates only; not a medical diagnosis or a substitute "
            "for a dermatologist."
        ),
        "cbm": {
            "predicted_class": system.CLASS_NAMES[cbm_class],
            "probabilities": dict(zip(system.CLASS_NAMES, map(float, cbm_probabilities))),
            "entropy_nats": float(
                -np.sum(cbm_probabilities * np.log(np.clip(cbm_probabilities, 1e-12, 1)))
            ),
        },
        "independent_auditor": {
            "architecture": "EfficientNet-B0",
            "predicted_class": system.CLASS_NAMES[auditor_class],
            "probabilities": dict(zip(system.CLASS_NAMES, map(float, auditor_probabilities))),
        },
        "baseline_comparator": {
            "architecture": "ResNet-18 image-only baseline",
            "predicted_class": system.CLASS_NAMES[baseline_class],
            "probabilities": dict(zip(system.CLASS_NAMES, map(float, baseline_probabilities))),
        },
        "concept_predictions": concept_results,
        "intervention_max_probability_changes": intervention_results,
        "concept_intervention_sensitivity": intervention_sensitivity,
        "stability_max_probability_change": {
            "cbm": cbm_stability,
            "auditor": auditor_stability,
        },
        "audit_comparison": {
            "status": audit_status,
            "cbm_and_auditor_agree": not disagreement,
            "baseline_agrees_with_cbm": baseline_class == cbm_class,
            "baseline_agrees_with_auditor": baseline_class == auditor_class,
            "auditor_validation_thresholds_valid": not alternate_auditor,
            "absolute_class_probability_differences": dict(
                zip(system.CLASS_NAMES, map(float, probability_differences))
            ),
            "maximum_absolute_probability_difference": float(
                probability_differences.max()
            ),
            "interpretation": (
                "The auditor is an independent image classifier, not ground truth or "
                "an error detector. Agreement does not establish correctness."
            ),
        },
        "flags": flags,
        "limitations": [
            "Auditor shares training data and labels with the CBM and is not ground truth.",
            "Confidence and perturbation thresholds are validation research heuristics, not medical decision thresholds.",
            (
                "An alternate auditor does not use the original auditor's confidence, "
                "class-weakness, or perturbation thresholds."
                if alternate_auditor
                else "Auditor confidence and perturbation flags use the selected run's saved thresholds."
            ),
            "Grad-CAM is a model-sensitivity visualization, not lesion segmentation or proof of clinical reasoning.",
            "Concept interventions measure model sensitivity and are not clinical counterfactuals.",
        ],
    }
    gradcam = (
        gradcam_overlay(
            concept_models, head, image, image_tensor, cbm_class
        )
        if include_gradcam
        else None
    )
    return record, gradcam


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--modality",
        choices=("dermoscopic",),
        required=True,
        help="Only dermoscopic images are supported by the selected run.",
    )
    parser.add_argument(
        "--case-id",
        help="Optional documented case identifier; never inferred from the filename.",
    )
    parser.add_argument("--no-gradcam", action="store_true")
    args = parser.parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")
    image_bytes = args.image.read_bytes()
    image, image_status = decode_image_upload(args.image.name, image_bytes)
    image_status["modality"] = args.modality
    image_status["source_path"] = str(args.image.resolve())
    image_status["case_id"] = args.case_id
    image_status["sha256"] = hashlib.sha256(image_bytes).hexdigest()
    output_dir = create_output_dir(args.output_dir)
    device = system.resolve_device(args.device)
    loaded = load_run(args.run_dir.resolve(), device)
    record, gradcam = run_image_inference(
        image,
        loaded,
        device,
        image_status=image_status,
        include_gradcam=not args.no_gradcam,
    )
    if gradcam is not None:
        (output_dir / "gradcam_sensitivity.png").write_bytes(gradcam)
        record["gradcam_path"] = "gradcam_sensitivity.png"
    (output_dir / "inference_audit_record.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(json.dumps(record, indent=2))
    print(f"Saved local inference outputs to {output_dir}")


if __name__ == "__main__":
    main()
