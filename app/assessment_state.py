from __future__ import annotations

import uuid


ACTIVE_ASSESSMENT_KEY = "active_assessment"
ASSESSMENT_HISTORY_KEY = "phase4_history"


def new_assessment(image_id: str, image_bytes: bytes, image_metadata: dict) -> dict:
    return {
        "assessment_id": uuid.uuid4().hex,
        "image_id": image_id,
        "image_bytes": image_bytes,
        "image_metadata": dict(image_metadata),
        "cbm": {"status": "not_started", "prediction": None},
        "auditor": {"status": "not_started", "prediction": None},
        "execution": {"status": "pending"},
        "verification": None,
        "assessment": None,
        "explanations": {"cbm": None, "auditor": None},
    }


def should_run_inference(active: dict | None, image_id: str) -> bool:
    if not active or active.get("image_id") != image_id:
        return True
    status = active.get("execution", {}).get("status")
    return status in {"pending", "invalid_image", "not_started", "failed"}


def store_inference_result(state, image_id: str, result: dict) -> dict:
    active = state.get(ACTIVE_ASSESSMENT_KEY)
    if active is None or active.get("image_id") != image_id:
        raise ValueError("The active assessment changed while inference was running.")
    active.update(result)
    active["image_id"] = image_id
    active["verification"] = None
    active["assessment"] = None
    state[ACTIVE_ASSESSMENT_KEY] = active
    return active


def store_verification(state, image_id: str, verification: dict, assessment: dict) -> dict:
    active = state.get(ACTIVE_ASSESSMENT_KEY)
    if active is None or active.get("image_id") != image_id:
        raise ValueError("The active assessment changed before verification.")
    active["verification"] = verification
    active["assessment"] = assessment
    state[ACTIVE_ASSESSMENT_KEY] = active
    return active


def restore_assessment(state, saved: dict) -> dict:
    required = {"image_id", "cbm", "auditor", "execution"}
    if not required.issubset(saved):
        raise ValueError("Saved case does not contain the inference results required for restoration.")
    restored = dict(saved)
    restored["image_bytes"] = None
    restored.setdefault("image_metadata", restored.get("image", {}))
    restored.setdefault("verification", None)
    restored.setdefault("assessment", None)
    restored.setdefault("explanations", {"cbm": None, "auditor": None})
    state[ACTIVE_ASSESSMENT_KEY] = restored
    return restored


def append_history(state, assessment: dict) -> None:
    history = list(state.get(ASSESSMENT_HISTORY_KEY, []))
    assessment_id = assessment.get("assessment_id", assessment.get("image_id"))
    if not any(
        item.get("assessment_id", item.get("image_id")) == assessment_id
        for item in history
    ):
        history.append(assessment)
    state[ASSESSMENT_HISTORY_KEY] = history
