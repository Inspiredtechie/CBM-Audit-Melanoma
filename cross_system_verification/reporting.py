from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
from datetime import datetime, timezone


def dashboard_statistics(results: list[dict]) -> dict:
    total = len(results)
    counts = Counter()
    cbm_confidences = []
    auditor_confidences = []
    cbm_distribution = Counter()
    auditor_distribution = Counter()
    for result in results:
        verification = result.get("verification") or {}
        status = verification.get("status", "verification_unavailable")
        counts[status] += 1
        cbm = result.get("cbm", {})
        auditor = result.get("auditor", {})
        if cbm.get("status") == "success":
            counts["cbm_success"] += 1
            diagnosis = cbm.get("prediction", {}).get("diagnosis", {})
            if diagnosis:
                cbm_distribution[diagnosis["predicted_class"]] += 1
                cbm_confidences.append(float(diagnosis["confidence"]))
        if auditor.get("status") == "success":
            counts["auditor_success"] += 1
            diagnosis = auditor.get("prediction", {})
            if diagnosis:
                auditor_distribution[diagnosis["predicted_class"]] += 1
                probabilities = diagnosis["class_probabilities"]
                predicted = diagnosis["predicted_class"]
                auditor_confidences.append(float(probabilities[predicted]))

    def percentage(count):
        return float(count / total) if total else 0.0

    return {
        "total_processed_cases": total,
        "successful_cbm_inferences": counts["cbm_success"],
        "successful_auditor_inferences": counts["auditor_success"],
        "direct_agreement_cases": counts["agreement"],
        "direct_disagreement_cases": counts["disagreement"],
        "taxonomy_mismatch_cases": counts["taxonomy_mismatch"],
        "uncertain_cases": counts["uncertain"],
        "incomplete_inferences": counts["incomplete"] + counts["partial_success"],
        "verification_unavailable_cases": counts["verification_unavailable"],
        "percentages": {
            "direct_agreement": percentage(counts["agreement"]),
            "direct_disagreement": percentage(counts["disagreement"]),
            "taxonomy_mismatch": percentage(counts["taxonomy_mismatch"]),
            "uncertain": percentage(counts["uncertain"]),
            "incomplete": percentage(counts["incomplete"] + counts["partial_success"]),
        },
        "cbm_class_distribution": dict(cbm_distribution),
        "auditor_class_distribution": dict(auditor_distribution),
        "average_cbm_confidence": (
            sum(cbm_confidences) / len(cbm_confidences) if cbm_confidences else None
        ),
        "average_auditor_confidence": (
            sum(auditor_confidences) / len(auditor_confidences)
            if auditor_confidences
            else None
        ),
    }


def case_history_record(result: dict) -> dict:
    return {
        "assessment_id": result.get("assessment_id"),
        "image_id": result.get("image_id"),
        "timestamp": result.get("execution", {}).get("completed_at"),
        "image_metadata": result.get("image", {}),
        "execution_status": result.get("execution", {}).get("status"),
        "execution": result.get("execution", {}),
        "image": result.get("image", {}),
        "cbm": result.get("cbm", {}),
        "auditor": result.get("auditor", {}),
        "verification": result.get("verification"),
        "assessment": result.get("assessment"),
        "explanations": {
            system: {
                key: value
                for key, value in explanation.items()
                if key.endswith("_path")
            }
            for system, explanation in result.get("explanations", {}).items()
            if isinstance(explanation, dict)
        },
        "cbm_prediction": (
            result.get("cbm", {}).get("prediction", {}).get("diagnosis")
            if result.get("cbm", {}).get("status") == "success"
            else None
        ),
        "auditor_prediction": (
            result.get("auditor", {}).get("prediction")
            if result.get("auditor", {}).get("status") == "success"
            else None
        ),
        "model_versions": {
            "cbm": (
                result.get("cbm", {}).get("prediction", {}).get("model")
                if result.get("cbm", {}).get("status") == "success"
                else None
            ),
            "auditor": (
                result.get("auditor", {}).get("model_identity")
                if result.get("auditor", {}).get("status") == "success"
                else None
            ),
        },
        "no_uploaded_image_content": True,
    }


def append_case_history(history_path: str | Path, record: dict) -> None:
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if path.is_file():
        records = json.loads(path.read_text(encoding="utf-8"))
    records.append(record)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def upsert_case_history(history_path: str | Path, record: dict) -> None:
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = load_case_history(path)
    record_id = record.get("assessment_id", record.get("image_id"))
    records = [
        item
        for item in records
        if item.get("assessment_id", item.get("image_id")) != record_id
    ]
    records.append(record)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def load_case_history(history_path: str | Path) -> list[dict]:
    path = Path(history_path)
    if not path.is_file():
        return []
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Case history must contain a JSON list: {path}")
    return records


def generate_case_report_json(assessment: dict) -> str:
    return json.dumps(
        {
            "report_type": "phase5_unified_research_assessment",
            "schema_version": assessment.get("schema_version", 1),
            "case_id": assessment.get("image_id"),
            "processing_timestamp": assessment.get("created_at"),
            "image_metadata": assessment.get("image", {}),
            "assessment_state": assessment.get("assessment_state"),
            "cbm": assessment.get("cbm"),
            "auditor": assessment.get("auditor"),
            "verification": assessment.get("verification"),
            "limitations": [
                "Academic research prototype.",
                "Not clinically validated.",
                "Softmax confidence is not a calibrated clinical risk estimate.",
                "Grad-CAM is model sensitivity, not lesion segmentation.",
                "Dataset provenance and similarity clearance remain unresolved.",
            ],
        },
        indent=2,
    )
