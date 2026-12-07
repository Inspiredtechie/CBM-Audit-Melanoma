from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from cross_system_verification.compatibility import (
    DIRECT_CANONICAL_CLASSES,
    canonical_auditor_class,
    canonical_cbm_class,
    conditional_shared_distribution,
    normalize_diagnostic_label,
    normalize_probability_distribution,
)


DEFAULT_CONFIDENCE = {
    "high": 0.70,
    "moderate": 0.50,
}


def validate_probability_dict(probabilities: dict[str, float]) -> dict[str, float]:
    values = {str(name): float(value) for name, value in probabilities.items()}
    if not values:
        raise ValueError("Probability distribution is empty.")
    if any(not math.isfinite(value) or value < 0 or value > 1 for value in values.values()):
        raise ValueError("Probability values must be finite values from zero to one.")
    total = sum(values.values())
    if not math.isclose(total, 1.0, abs_tol=1e-5):
        raise ValueError(f"Probability distribution sums to {total}, not one.")
    return values


def predictive_entropy(probabilities: dict[str, float]) -> float:
    values = validate_probability_dict(probabilities)
    return float(-sum(value * math.log(value) for value in values.values() if value > 0))


def confidence_category(confidence: float, thresholds: dict[str, float] | None = None) -> str:
    thresholds = thresholds or DEFAULT_CONFIDENCE
    high = float(thresholds["high"])
    moderate = float(thresholds["moderate"])
    if confidence >= high:
        return "high"
    if confidence >= moderate:
        return "moderate"
    return "low"


def probability_metrics(
    cbm_probabilities: dict[str, float],
    auditor_probabilities: dict[str, float],
) -> dict:
    cbm = validate_probability_dict(cbm_probabilities)
    auditor = validate_probability_dict(auditor_probabilities)
    cbm_shared = conditional_shared_distribution(cbm, "cbm")
    auditor_shared = conditional_shared_distribution(auditor, "auditor")
    names = ("BCC", "Nevus", "Melanoma")
    a = np.asarray([cbm_shared[name] for name in names], dtype=float)
    b = np.asarray([auditor_shared[name] for name in names], dtype=float)
    total_variation = float(np.abs(a - b).sum() / 2.0)
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) if np.linalg.norm(a) and np.linalg.norm(b) else 0.0
    midpoint = (a + b) / 2.0

    def js_component(p, q):
        values = []
        for x, y, m in zip(p, q, midpoint):
            if x > 0:
                values.append(x * math.log(x / m))
            if y > 0:
                values.append(y * math.log(y / m))
        return sum(values) / 2.0

    js = float(js_component(a, b))
    differences = {
        name: float(cbm_shared[name] - auditor_shared[name])
        for name in names
    }
    return {
        "restricted": True,
        "shared_classes": list(names),
        "interpretation": (
            "Each distribution is renormalized over BCC, Nevus/NV, and "
            "Melanoma/MEL only. These conditional values exclude probability mass "
            "from all other model classes and are not the complete model "
            "distributions or overall diagnostic confidence."
        ),
        "cbm_conditional": cbm_shared,
        "auditor_conditional": auditor_shared,
        "probability_differences": differences,
        "absolute_probability_differences": {
            name: abs(value) for name, value in differences.items()
        },
        "jensen_shannon_divergence": js,
        "cosine_similarity": cosine,
        "total_variation_distance": total_variation,
    }


def extract_predictions(orchestrated: dict) -> tuple[str | None, str | None, dict | None, dict | None]:
    cbm = orchestrated.get("cbm", {})
    auditor = orchestrated.get("auditor", {})
    cbm_prediction = cbm.get("prediction")
    auditor_prediction = auditor.get("prediction")
    cbm_class = None
    auditor_class = None
    cbm_probabilities = None
    auditor_probabilities = None
    if cbm_prediction:
        cbm_class = cbm_prediction.get("diagnosis", {}).get("predicted_class")
        cbm_probabilities = cbm_prediction.get("diagnosis", {}).get("probabilities")
    if auditor_prediction:
        auditor_class = auditor_prediction.get("predicted_class")
        auditor_probabilities = auditor_prediction.get("class_probabilities")
    return cbm_class, auditor_class, cbm_probabilities, auditor_probabilities


def confidence_summary(
    probabilities: dict[str, float],
    predicted_class: str,
    thresholds: dict[str, float] | None = None,
    *,
    system: str | None = None,
) -> dict:
    validated = validate_probability_dict(probabilities)
    if system is not None:
        predicted_class = normalize_diagnostic_label(system, predicted_class)
        if predicted_class is None:
            raise ValueError(f"Unknown {system} prediction class.")
        validated = validate_probability_dict(
            normalize_probability_distribution(validated, system)
        )
    if predicted_class not in validated:
        raise ValueError(
            f"Predicted class {predicted_class!r} is missing from its probability distribution."
        )
    ordered = sorted(validated.values(), reverse=True)
    confidence = float(validated[predicted_class])
    margin = float(ordered[0] - ordered[1]) if len(ordered) > 1 else float(ordered[0])
    return {
        "maximum_probability": float(max(validated.values())),
        "predicted_probability": confidence,
        "margin": margin,
        "entropy_nats": predictive_entropy(validated),
        "category": confidence_category(confidence, thresholds),
    }


def verification_narrative(status: str, cbm_class: str | None, auditor_class: str | None,
                          cbm_confidence: float | None, auditor_confidence: float | None) -> str:
    if status == "agreement":
        canonical = canonical_cbm_class(cbm_class)
        category = {
            "BCC": "BCC",
            "NV": "nevus",
            "MEL": "melanoma",
        }.get(canonical, "shared")
        return (
            f"Both models independently predicted compatible {category} categories "
            f"(CBM: {cbm_class}; Auditor: {auditor_class}). Their diagnostic predictions "
            "agree under the configured compatibility mapping. Agreement does not "
            "establish diagnostic correctness."
        )
    if status == "disagreement":
        return (
            f"The CBM predicted {cbm_class} while the independent auditor predicted {auditor_class}. "
            "The canonical predictions differ within the directly comparable categories. "
            "Further expert assessment is required; neither system is automatically preferred."
        )
    if status == "taxonomy_mismatch":
        return (
            f"The CBM predicted {cbm_class} while the auditor predicted {auditor_class}. "
            "There is no explicitly supported direct equivalence for this label pair in "
            "the configured compatibility mapping."
        )
    if status == "uncertain":
        return "At least one system is in a low-confidence category. The predictions should be interpreted cautiously."
    if status in {"incomplete", "partial_success"}:
        return "One inference did not complete. Cross-system verification is incomplete; no missing prediction was fabricated."
    if status == "verification_unavailable":
        return "Both inference calls failed. A verification result is unavailable."
    return "The verification framework could not classify this result."


def verify_orchestrated_result(orchestrated: dict, thresholds: dict[str, float] | None = None) -> dict:
    cbm_class, auditor_class, cbm_probabilities, auditor_probabilities = extract_predictions(orchestrated)
    cbm_status = orchestrated.get("cbm", {}).get("status")
    auditor_status = orchestrated.get("auditor", {}).get("status")
    if cbm_status != "success" or auditor_status != "success":
        if cbm_status == "failed" and auditor_status == "failed":
            status = "verification_unavailable"
        else:
            status = "incomplete"
        return {
            "status": status,
            "cbm_canonical_class": canonical_cbm_class(cbm_class),
            "auditor_canonical_class": canonical_auditor_class(auditor_class),
            "cbm_matched_class": None,
            "auditor_matched_class": None,
            "probability_comparison": None,
            "cbm_confidence": None,
            "auditor_confidence": None,
            "narrative": verification_narrative(status, cbm_class, auditor_class, None, None),
        }
    if cbm_probabilities is None or auditor_probabilities is None:
        raise ValueError("Successful inference results must contain probability distributions.")
    cbm_probabilities = validate_probability_dict(cbm_probabilities)
    auditor_probabilities = validate_probability_dict(auditor_probabilities)
    cbm_canonical = canonical_cbm_class(cbm_class)
    auditor_canonical = canonical_auditor_class(auditor_class)
    cbm_confidence = (
        confidence_summary(cbm_probabilities, cbm_class, thresholds, system="cbm")
        if cbm_canonical is not None
        else None
    )
    auditor_confidence = (
        confidence_summary(
            auditor_probabilities,
            auditor_class,
            thresholds,
            system="auditor",
        )
        if auditor_canonical is not None
        else None
    )
    matched = (
        cbm_canonical
        if cbm_canonical in DIRECT_CANONICAL_CLASSES
        and cbm_canonical == auditor_canonical
        else None
    )
    if (
        cbm_canonical not in DIRECT_CANONICAL_CLASSES
        or auditor_canonical not in DIRECT_CANONICAL_CLASSES
    ):
        status = "taxonomy_mismatch"
    elif cbm_confidence["category"] == "low" or auditor_confidence["category"] == "low":
        status = "uncertain"
    elif cbm_canonical == auditor_canonical:
        status = "agreement"
    else:
        status = "disagreement"
    comparison = probability_metrics(cbm_probabilities, auditor_probabilities)
    return {
        "status": status,
        "matched_class": matched,
        "cbm_canonical_class": cbm_canonical,
        "auditor_canonical_class": auditor_canonical,
        "cbm_matched_class": cbm_class if matched is not None else None,
        "auditor_matched_class": auditor_class if matched is not None else None,
        "probability_comparison": comparison,
        "cbm_confidence": cbm_confidence,
        "auditor_confidence": auditor_confidence,
        "confidence_difference": (
            float(
                cbm_confidence["maximum_probability"]
                - auditor_confidence["maximum_probability"]
            )
            if cbm_confidence is not None and auditor_confidence is not None
            else None
        ),
        "narrative": verification_narrative(
            status,
            cbm_class,
            auditor_class,
            cbm_confidence["predicted_probability"] if cbm_confidence else None,
            auditor_confidence["predicted_probability"] if auditor_confidence else None,
        ),
    }
