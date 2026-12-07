from __future__ import annotations

import json
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).with_name("diagnostic_compatibility.json")
SHARED_CLASS_NAMES = ("BCC", "Nevus", "Melanoma")
CBM_CLASSES = ("BCC", "Nevus", "Melanoma", "Miscellaneous", "SK")
AUDITOR_CLASSES = ("MEL", "NV", "BCC", "AKIEC", "BKL", "VASC", "DF")
DIRECT_CANONICAL_CLASSES = frozenset({"BCC", "NV", "MEL"})

_CBM_LABEL_ALIASES = {
    "bcc": "BCC",
    "nevus": "NV",
    "nv": "NV",
    "melanoma": "MEL",
    "mel": "MEL",
    "sk": "SK",
    "miscellaneous": "MISC",
    "misc": "MISC",
}
_AUDITOR_LABEL_ALIASES = {
    "mel": "MEL",
    "melanoma": "MEL",
    "nv": "NV",
    "nevus": "NV",
    "bcc": "BCC",
    "akiec": "AKIEC",
    "bkl": "BKL",
    "vasc": "VASC",
    "df": "DF",
}


def load_compatibility(config_path: str | Path = DEFAULT_CONFIG) -> dict:
    path = Path(config_path)
    config = json.loads(path.read_text(encoding="utf-8"))
    validate_compatibility(config)
    return config


def validate_compatibility(config: dict) -> None:
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported diagnostic compatibility schema version.")
    shared = tuple(config.get("shared_classes", []))
    if shared != SHARED_CLASS_NAMES:
        raise ValueError("Shared classes must be BCC, Nevus, and Melanoma.")
    direct = config.get("direct_mappings", {})
    expected = {
        "BCC": "BCC",
        "Nevus": "NV",
        "Melanoma": "MEL",
    }
    if direct != expected:
        raise ValueError("Direct diagnostic mappings do not match the scientific mapping.")
    unmatched = config.get("unmatched", {})
    if unmatched.get("cbm_classes", {}).get("SK") != ["BKL"]:
        raise ValueError("SK/BKL must remain explicitly unmatched.")


def normalize_diagnostic_label(system: str, label: str | None) -> str | None:
    """Normalize an explicitly supported model label; never infer fuzzy matches."""
    if not isinstance(label, str):
        return None
    aliases = {
        "cbm": _CBM_LABEL_ALIASES,
        "auditor": _AUDITOR_LABEL_ALIASES,
    }.get(system)
    if aliases is None:
        raise ValueError(f"Unknown model system: {system}")
    return aliases.get(label.strip().casefold())


def canonical_auditor_class(auditor_class: str) -> str | None:
    return normalize_diagnostic_label("auditor", auditor_class)


def canonical_cbm_class(cbm_class: str) -> str | None:
    return normalize_diagnostic_label("cbm", cbm_class)


def normalize_probability_distribution(
    probabilities: dict[str, float],
    system: str,
) -> dict[str, float]:
    normalized = {}
    for label, probability in probabilities.items():
        canonical = normalize_diagnostic_label(system, label)
        if canonical is None:
            raise ValueError(f"Unknown {system} probability class: {label}")
        if canonical in normalized:
            raise ValueError(
                f"Multiple {system} probability labels normalize to {canonical}."
            )
        normalized[canonical] = float(probability)
    return normalized


def validate_prediction_class(system: str, predicted_class: str) -> str:
    canonical = normalize_diagnostic_label(system, predicted_class)
    if canonical is None:
        raise ValueError(f"Unknown {system} prediction class: {predicted_class}")
    return predicted_class


def matched_pair(cbm_class: str, auditor_class: str) -> str | None:
    validate_prediction_class("cbm", cbm_class)
    validate_prediction_class("auditor", auditor_class)
    cbm_canonical = canonical_cbm_class(cbm_class)
    auditor_canonical = canonical_auditor_class(auditor_class)
    if (
        cbm_canonical in DIRECT_CANONICAL_CLASSES
        and cbm_canonical == auditor_canonical
    ):
        return cbm_canonical
    return None


def direct_prediction_agreement(cbm_class: str, auditor_class: str) -> bool | None:
    validate_prediction_class("cbm", cbm_class)
    validate_prediction_class("auditor", auditor_class)
    cbm_canonical = canonical_cbm_class(cbm_class)
    auditor_canonical = canonical_auditor_class(auditor_class)
    if (
        cbm_canonical not in DIRECT_CANONICAL_CLASSES
        or auditor_canonical not in DIRECT_CANONICAL_CLASSES
    ):
        return None
    return cbm_canonical == auditor_canonical


def unmatched_prediction(cbm_class: str, auditor_class: str) -> dict:
    validate_prediction_class("cbm", cbm_class)
    validate_prediction_class("auditor", auditor_class)
    matched = matched_pair(cbm_class, auditor_class)
    return {
        "cbm": cbm_class,
        "auditor": auditor_class,
        "directly_matched": matched is not None,
        "canonical_matched_class": matched,
    }


def conditional_shared_distribution(
    probabilities: dict[str, float],
    system: str,
) -> dict[str, float]:
    if system not in {"cbm", "auditor"}:
        raise ValueError(f"Unknown model system: {system}")
    source = normalize_probability_distribution(probabilities, system)
    missing = DIRECT_CANONICAL_CLASSES.difference(source)
    if missing:
        raise ValueError(
            f"{system} probability distribution is missing shared classes: "
            f"{', '.join(sorted(missing))}."
        )
    total = sum(source[name] for name in DIRECT_CANONICAL_CLASSES)
    if total <= 0:
        raise ValueError("No probability mass is available for shared classes.")
    display_names = {"BCC": "BCC", "NV": "Nevus", "MEL": "Melanoma"}
    return {
        display_names[canonical]: float(source[canonical] / total)
        for canonical in ("BCC", "NV", "MEL")
    }


def mapping_coverage(cbm_prediction: str, auditor_prediction: str) -> dict:
    matched = matched_pair(cbm_prediction, auditor_prediction)
    cbm_direct = canonical_cbm_class(cbm_prediction) in DIRECT_CANONICAL_CLASSES
    auditor_direct = (
        canonical_auditor_class(auditor_prediction) in DIRECT_CANONICAL_CLASSES
    )
    direct_count = int(cbm_direct) + int(auditor_direct)
    return {
        "shared_classes": list(SHARED_CLASS_NAMES),
        "matched_class_in_both": matched,
        "cbm_prediction_in_direct_mapping": cbm_direct,
        "auditor_prediction_in_direct_mapping": auditor_direct,
        "mapping_coverage_count": direct_count,
        "mapping_coverage_denominator": 2,
    }
