from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


ASSESSMENT_SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_cbm_assessment(orchestrated: dict) -> dict:
    cbm = orchestrated.get("cbm", {})
    if cbm.get("status") != "success":
        return {
            "status": "failed",
            "diagnosis": None,
            "probabilities": None,
            "concepts": None,
            "concept_probability_vector": None,
            "model_identity": None,
        }
    prediction = cbm["prediction"]
    diagnosis = prediction["diagnosis"]
    return {
        "status": "success",
        "diagnosis": diagnosis["predicted_class"],
        "confidence": float(diagnosis["confidence"]),
        "probabilities": dict(diagnosis["probabilities"]),
        "concepts": {
            name: {
                "predicted_class": output["predicted_class"],
                "confidence": float(output["confidence"]),
                "probabilities": dict(output["probabilities"]),
            }
            for name, output in prediction["concepts"].items()
        },
        "concept_probability_vector": list(prediction["concept_probability_vector"]),
        "model_identity": prediction["model"],
    }


def extract_auditor_assessment(orchestrated: dict) -> dict:
    auditor = orchestrated.get("auditor", {})
    if auditor.get("status") != "success":
        return {
            "status": "failed",
            "diagnosis": None,
            "probabilities": None,
            "confidence": None,
            "model_identity": auditor.get("model_identity"),
        }
    prediction = auditor["prediction"]
    probabilities = dict(prediction["class_probabilities"])
    diagnosis = prediction["predicted_class"]
    return {
        "status": "success",
        "diagnosis": diagnosis,
        "confidence": float(probabilities[diagnosis]),
        "probabilities": probabilities,
        "model_identity": prediction,
    }


def build_unified_assessment(orchestrated: dict, verification: dict) -> dict:
    cbm = extract_cbm_assessment(orchestrated)
    auditor = extract_auditor_assessment(orchestrated)
    status = verification["status"]
    if status == "agreement":
        state = "direct_agreement"
    elif status == "disagreement":
        state = "direct_disagreement"
    elif status == "taxonomy_mismatch":
        state = "taxonomy_mismatch"
    elif status == "uncertain":
        state = "uncertain_assessment"
    elif status == "incomplete":
        state = "partial_inference"
    else:
        state = "verification_unavailable"
    return {
        "schema_version": ASSESSMENT_SCHEMA_VERSION,
        "assessment_type": "research_cross_system_comparison",
        "created_at": utc_now(),
        "image": dict(orchestrated.get("image", {})),
        "image_id": orchestrated.get("image_id"),
        "assessment_state": state,
        "cbm": cbm,
        "auditor": auditor,
        "verification": dict(verification),
        "unsupported_claim": (
            "This result is a model comparison, not a diagnosis and not a clinical "
            "assessment of benign or malignant disease."
        ),
    }
