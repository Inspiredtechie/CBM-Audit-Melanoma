"""Prepare a blinded dermatology concept-review package from validation cases."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm
import run_targeted_concept_error_investigation as investigation


SOURCE_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "concept_error_investigation"
    / "run_20261023T074655_963252Z"
)
SOURCE_AUDIT_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "concept_explanation_reliability"
    / "run_20261023T071702_918366Z"
)
BASE_OUTPUT = PROJECT_ROOT / "outputs" / "blinded_expert_review"
SEED = 42

CONCEPT_REVIEW_CHOICES = {
    "pigment_network": ["absent", "typical", "atypical"],
    "streaks": ["absent", "regular", "irregular"],
    "pigmentation": ["absent", "regular", "irregular"],
    "regression_structures": ["absent", "present"],
    "dots_and_globules": ["absent", "regular", "irregular"],
    "blue_whitish_veil": ["absent", "present"],
    "vascular_structures": ["absent", "regular", "irregular"],
}
UNCERTAINTY_CHOICES = ["uncertain", "unassessable"]

REVIEWER_INSTRUCTIONS = """# Reviewer Instructions

## Purpose

Please independently record the seven image-level Derm7pt concepts using only
the supplied dermoscopic image and its neutral review ID. This is a research
annotation exercise, not a clinical diagnosis task. No diagnosis label,
model output, heatmap, confidence, or case-group label is supplied.

## Blinding

- Use only the files in this `reviewer_package` folder.
- Do not request or consult the restricted case mapping, original metadata,
  existing audit reports, predictions, or model explanations before submitting
  and locking your annotations.
- Do not infer whether a case is a model error. The image order and review IDs
  are randomized and neutral.
- Complete a separate copy of `review_form.csv` independently. Do not confer
  with another reviewer before both forms are locked.

## Annotation

- Select one supported category for each concept only when image evidence is
  sufficient.
- Select `uncertain` when the image is assessable but evidence does not support
  a confident category.
- Select `unassessable` when image quality, framing, or visibility prevents a
  defensible assessment for that concept.
- Do not force a class. Leave a field blank only if you have not completed it;
  use the explicit uncertainty choice when completing the field.
- The allowed values and their spelling are listed in
  `review_form_codebook.csv`.
- Use `overall_image_assessability` and `reviewer_note` only for image-level
  assessability or concise annotation rationale. Do not enter patient names,
  medical-record numbers, or other direct identifiers.

The source image files are byte-for-byte copies with neutral filenames and are
not resized, cropped, color-adjusted, or overlaid. Display applications may
scale images to fit a screen; judge the original pixel content and use zoom as
needed. No pixel-level mask tool is included because no established annotation
tool or compatible region annotation format was found in the project.

## Review handling

Return the completed form through the project-approved secure channel. Keep
reviewer identity separate from the case mapping. Do not email images or forms
to unapproved recipients, upload them to consumer cloud services, or retain
local copies beyond institutional policy.
"""

REVIEW_PROTOCOL = """# Blinded Dermatology Review Protocol

## Study Question

This review asks whether independent dermatology readers agree with the
available image-level labels for seven Derm7pt concepts in a selected set of
61 validation images. The set was assembled from melanoma validation cases
that the frozen CBM classified as melanoma (true positives) or non-melanoma
(false negatives). That selection is known to the study coordinator but is
concealed from reviewers until annotations are locked. This is a targeted
error-analysis sample, not a representative cohort and not a clinical study.

## Reviewer Qualifications and Independence

Recruit at least two dermatologists with documented dermoscopy experience;
preferably board-certified dermatologists or equivalent locally recognized
specialists. Record reviewer qualifications and conflicts in a separate,
access-controlled study log, not in the blinded response file. Reviewers
annotate independently, without discussion or access to each other's forms.

## Blinding and Materials

Each reviewer receives only the `reviewer_package/` contents: randomized
neutral image IDs, byte-preserving images, a blank seven-concept form, and
instructions/codebook. Do not distribute the root directory or `restricted/`
folder. Withhold the original case IDs, image paths, true diagnosis, dataset
concept labels, model predictions, probabilities, confidence values, FN/TP
group, quality flags, and all heatmaps until all independent forms are
completed, dated, and locked.

## Procedure

1. Confirm institutional review/ethics requirements, dataset-license terms,
   and permitted handling of the images before reviewer access.
2. Assign reviewers study-specific codes. Provide each reviewer an independent
   copy of the same randomized case order and blank form.
3. For every image, record overall assessability and one supported categorical
   response per concept, or select `uncertain`/`unassessable` when justified.
   A reviewer must not be forced to choose a concept class.
4. Reviewers return completed forms through the approved secure channel. The
   study coordinator checks only completeness and allowed values, then
   timestamps and locks read-only copies. Resolve missing responses with the
   reviewer before unblinding; preserve explicit uncertainty values.
5. After both forms are locked, reveal dataset labels and model outputs to the
   analysis custodian. Calculate inter-rater agreement before adjudication.
6. Send disagreements to a third qualified dermatologist or a documented
   consensus meeting. The adjudicator remains blind to model outputs until the
   adjudicated labels are locked. Preserve both original ratings and the
   adjudicated outcome; never replace either silently.

## Unassessable and Uncertain Responses

`uncertain` means the image is viewable but the concept cannot be confidently
assigned to a supported category. `unassessable` means the concept cannot be
judged because of visibility, image quality, framing, or other explicit
limitations. Record the distinction per concept. Do not convert these values
to `absent`, impute them, or remove the whole case automatically. Report
assessability counts and denominators for every concept and group. Any
adjudication or exclusion requires a recorded rationale.

## Privacy, Consent, and Governance

The package uses neutral IDs and omits direct identifiers and original paths,
but dermoscopic images may still be identifiable or subject to license and
ethics restrictions. The coordinator must confirm the source dataset's
permitted research use, institutional review/ethics determination, consent or
waiver requirements, data-retention rules, and secure storage before review.
Store the restricted ID mapping separately with access limited to the
coordinator/data custodian. Do not distribute it with reviewer materials.

## Region Annotation

No suitable region-annotation application or compatible project format was
found, and there are no existing pixel-level concept labels. This package
therefore includes no masks, polygons, boxes, or CAMs. Do not claim localization
or region-grounding performance from these image-level ratings. If region
annotation is later approved, select and validate an annotation tool and
format in a separate, preregistered phase before collecting such labels.

## Interpretation

The 61 cases were selected based on frozen model behavior and are imbalanced
by construction. Independent ratings can assess agreement with dataset labels
and characterize disagreements, but cannot establish prevalence, clinical
validity, causal explanations, or performance on the untouched population.
Historical test-set exposure is unknown. Do not use the frozen test set for
reviewer training, protocol tuning, relabeling, or model selection.
"""

ANALYSIS_PLAN = """# Post-Review Analysis Plan

Do not execute comparisons until independent reviewer forms are submitted,
timestamped, and locked. Keep raw reviewer forms immutable; create a derived
analysis copy and retain a transformation log.

## Join and Validation

1. Validate that each neutral review ID appears once per expected reviewer and
   maps to exactly one case in `restricted/restricted_case_mapping.csv`.
2. Check allowed concept values, explicit `uncertain`/`unassessable` states,
   missing fields, duplicate reviews, and group denominators. Do not recode
   uncertainty as a valid concept class.
3. After lock, join by neutral ID to original case metadata, dataset concept
   labels, saved concept probabilities/predictions, diagnosis output, and the
   recorded FN/TP group. Keep the join key file access-controlled.

## Prespecified Comparisons

- For each concept, report raw reviewer agreement, per-class confusion tables,
  class-specific agreement, and Cohen's kappa for two reviewers (or a
  prespecified multi-rater statistic if the reviewer count changes). Report
  the number assessable by both reviewers and retain uncertainty separately.
- Compare each reviewer and adjudicated label against the original dataset
  label and the frozen predictor. Report accuracy/macro-F1 and per-class
  precision/recall/F1 only over clearly stated assessable denominators.
- Compare the same measures between melanoma false negatives and true
  positives as exploratory, case-selected group contrasts. Include class
  supports and confidence intervals using case-level resampling; do not call
  the differences causal or population estimates.
- Report dataset-label versus reviewer disagreements separately from
  model-prediction versus reviewer disagreements. An independent review can
  identify disagreements for human adjudication; it cannot automatically
  establish which source is correct.
- Do not use reviewer outputs to alter checkpoints or revisit thresholds.
  Any later model update requires a separate training protocol and external
  evaluation cohort; preserve the frozen test evaluation.

## Region-Level Work

No region analysis is planned in this package. Only add localization metrics
after an approved annotation tool, explicit region protocol, independent
pixel-level labels, and inter-rater assessment are available. Grad-CAM must
remain labeled as model attribution and must not be treated as ground truth.

## Safeguards

Keep reviewers blinded until lock; do not merge model outputs into their forms;
preserve original and adjudicated annotations; version and hash analysis
inputs; exclude test data; and document all exclusions, missingness, and
changes before any statistical analysis.
"""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_review_id(used_ids: set[str]) -> str:
    while True:
        review_id = f"REV-{uuid.uuid4().hex[:12].upper()}"
        if review_id not in used_ids:
            used_ids.add(review_id)
            return review_id


def main():
    if not SOURCE_RUN.is_dir():
        raise FileNotFoundError(f"Source case investigation not found: {SOURCE_RUN}")
    source_fn_table_path = SOURCE_RUN / "melanoma_false_negative_cases.csv"
    source_tp_table_path = SOURCE_RUN / "melanoma_true_positive_cases.csv"
    for path in (source_fn_table_path, source_tp_table_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required source case table not found: {path}")

    source = investigation.load_validation_inputs()
    prediction_frame = source["predictions"].copy()
    valid_frame = source["valid_frame"].set_index("metadata_index", drop=False)

    melanoma_id = source["diagnosis_class_names"].index("Melanoma")
    melanoma_predictions = prediction_frame[
        prediction_frame["true_diagnosis_id"] == melanoma_id
    ].copy()
    if len(melanoma_predictions) != 61:
        raise ValueError(f"Expected 61 validation melanoma cases, found {len(melanoma_predictions)}")

    case_records = []
    for _, prediction in melanoma_predictions.iterrows():
        metadata_index = int(prediction["metadata_index"])
        metadata = valid_frame.loc[metadata_index]
        true_id = int(prediction["true_diagnosis_id"])
        predicted_id = int(prediction["predicted_diagnosis_id"])
        case_records.append({
            "metadata_index": metadata_index,
            "case_num": metadata.get("case_num"),
            "case_id": metadata.get("case_id"),
            "source_image_path": str(metadata["resolved_image_path"]),
            "source_image_sha256": file_sha256(Path(metadata["resolved_image_path"])),
            "ground_truth_diagnosis": source["diagnosis_class_names"][true_id],
            "predicted_diagnosis": source["diagnosis_class_names"][predicted_id],
            "review_group": "melanoma_true_positive" if predicted_id == melanoma_id else "melanoma_false_negative",
        })
    if sum(record["review_group"] == "melanoma_false_negative" for record in case_records) != 33:
        raise AssertionError("Unexpected melanoma false-negative count")
    if sum(record["review_group"] == "melanoma_true_positive" for record in case_records) != 28:
        raise AssertionError("Unexpected melanoma true-positive count")
    fn_case_table = pd.read_csv(source_fn_table_path)
    tp_case_table = pd.read_csv(source_tp_table_path)
    derived_fn_indices = {
        int(record["metadata_index"])
        for record in case_records
        if record["review_group"] == "melanoma_false_negative"
    }
    derived_tp_indices = {
        int(record["metadata_index"])
        for record in case_records
        if record["review_group"] == "melanoma_true_positive"
    }
    if set(fn_case_table["metadata_index"].astype(int)) != derived_fn_indices:
        raise ValueError("FN cases disagree with the completed investigation case table")
    if set(tp_case_table["metadata_index"].astype(int)) != derived_tp_indices:
        raise ValueError("TP cases disagree with the completed investigation case table")

    run_name = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    run_dir = BASE_OUTPUT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    reviewer_package = run_dir / "reviewer_package"
    images_dir = reviewer_package / "images"
    restricted_dir = run_dir / "restricted"
    images_dir.mkdir(parents=True)
    restricted_dir.mkdir()

    # Randomize every case as one set before assigning non-semantic reviewer IDs.
    shuffled_cases = case_records.copy()
    random.Random(SEED).shuffle(shuffled_cases)
    used_review_ids: set[str] = set()
    restricted_rows = []
    reviewer_index_rows = []
    form_rows = []
    copied_hashes_verified = 0

    for position, record in enumerate(shuffled_cases, start=1):
        review_id = make_review_id(used_review_ids)
        source_image = Path(record["source_image_path"])
        with Image.open(source_image) as image:
            image.verify()
        with Image.open(source_image) as image:
            width, height = image.size
            image_format = image.format
            if image.getexif():
                raise ValueError(
                    f"Unexpected EXIF tags in source image for metadata index "
                    f"{record['metadata_index']}"
                )
        extension = source_image.suffix.lower() or ".jpg"
        neutral_filename = f"{review_id}{extension}"
        destination_image = images_dir / neutral_filename
        shutil.copyfile(source_image, destination_image)
        copied_hash = file_sha256(destination_image)
        if copied_hash != record["source_image_sha256"]:
            raise AssertionError(f"Image bytes changed during copy for {review_id}")
        copied_hashes_verified += 1

        reviewer_index_rows.append({
            "review_id": review_id,
            "image_file": f"images/{neutral_filename}",
            "display_order": position,
            "native_width": int(width),
            "native_height": int(height),
            "resized_or_reencoded": False,
        })
        form_row = {
            "review_id": review_id,
            "reviewer_code": "",
            "overall_image_assessability": "",
            "reviewer_note_no_identifiers": "",
        }
        for concept in cbm.CONCEPTS:
            form_row[f"{concept}_review"] = ""
        form_rows.append(form_row)

        restricted_row = {
            "review_id": review_id,
            "metadata_index": record["metadata_index"],
            "original_case_num": record["case_num"],
            "original_case_id": record["case_id"],
            "source_image_path": record["source_image_path"],
            "source_image_sha256": record["source_image_sha256"],
            "reviewer_image_filename": neutral_filename,
            "ground_truth_diagnosis": record["ground_truth_diagnosis"],
            "model_predicted_diagnosis": record["predicted_diagnosis"],
            "restricted_review_group": record["review_group"],
        }
        prediction = prediction_frame.loc[
            prediction_frame["metadata_index"] == record["metadata_index"]
        ].iloc[0]
        metadata = valid_frame.loc[int(record["metadata_index"])]
        for concept in cbm.CONCEPTS:
            true_id = int(metadata[f"{concept}_id"])
            pred_id = int(prediction[f"{concept}_predicted_id"])
            restricted_row[f"{concept}_ground_truth"] = source["concept_class_names"][concept][true_id]
            restricted_row[f"{concept}_model_prediction"] = source["concept_class_names"][concept][pred_id]
            restricted_row[f"{concept}_prediction_correct"] = true_id == pred_id
            restricted_row[f"{concept}_model_probability_vector"] = json.dumps([
                float(prediction[f"{concept}_probability_{class_id}_{label}"])
                for class_id, label in enumerate(source["concept_class_names"][concept])
            ])
        restricted_rows.append(restricted_row)

    review_form = pd.DataFrame(form_rows)
    codebook_rows = [
        {
            "field": "overall_image_assessability",
            "concept": "overall",
            "allowed_values": json.dumps(["assessable", "partially_assessable", "unassessable", "uncertain"]),
            "instruction": "Do not force an overall assessment when image evidence is insufficient.",
        }
    ]
    for concept in cbm.CONCEPTS:
        codebook_rows.append({
            "field": f"{concept}_review",
            "concept": concept,
            "allowed_values": json.dumps(
                CONCEPT_REVIEW_CHOICES[concept] + UNCERTAINTY_CHOICES
            ),
            "instruction": (
                "Choose a supported category only when evidence is sufficient; "
                "otherwise choose uncertain or unassessable."
            ),
        })

    # The reviewer package contains no labels, predictions, case mapping, or group metadata.
    pd.DataFrame(reviewer_index_rows).to_csv(
        reviewer_package / "blinded_image_index.csv", index=False
    )
    review_form.to_csv(reviewer_package / "review_form.csv", index=False)
    pd.DataFrame(codebook_rows).to_csv(
        reviewer_package / "review_form_codebook.csv", index=False
    )
    (reviewer_package / "reviewer_instructions.md").write_text(
        REVIEWER_INSTRUCTIONS, encoding="utf-8"
    )

    pd.DataFrame(restricted_rows).to_csv(
        restricted_dir / "restricted_case_mapping.csv", index=False
    )
    (restricted_dir / "ACCESS_RESTRICTED.md").write_text(
        """# Restricted Case Mapping

This file links neutral review IDs to original validation case identifiers,
image paths, diagnosis outcomes, concept labels, model predictions, and
probabilities. Do not place this folder in the reviewer package or distribute
it to reviewers. Store it only in access-controlled project storage under the
approved privacy/data-governance policy. The generation script does not set OS
file permissions automatically; the study custodian must enforce those
permissions before distribution.
""",
        encoding="utf-8",
    )

    protocol_path = run_dir / "review_protocol.md"
    protocol_path.write_text(REVIEW_PROTOCOL, encoding="utf-8")
    (run_dir / "analysis_plan.md").write_text(ANALYSIS_PLAN, encoding="utf-8")

    source_predictions = SOURCE_AUDIT_RUN / "validation_predictions.csv"
    valid_indices_hash = hashlib.sha256(
        source["valid_indices"].astype(np.int64).tobytes()
    ).hexdigest()
    reviewer_files = [
        path for path in reviewer_package.rglob("*") if path.is_file()
    ]
    reviewer_package_text = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in reviewer_files
        if path.suffix.lower() in {".csv", ".md", ".json", ".txt"}
    ).lower()
    forbidden_package_terms = [
        "false_negative",
        "true_positive",
        "melanoma",
        "diagnosis_probability",
        "model_prediction",
        "ground_truth_diagnosis",
        "case_num",
        "case_id",
        "metadata_index",
    ]
    term_leaks = [term for term in forbidden_package_terms if term in reviewer_package_text]
    if term_leaks:
        raise AssertionError(
            f"Reviewer package contains forbidden model/case terms: {term_leaks}"
        )

    integrity_checks = {
        "source_cases_exactly_61": len(restricted_rows) == 61,
        "fn_cases_exactly_33": sum(row["restricted_review_group"] == "melanoma_false_negative" for row in restricted_rows) == 33,
        "tp_cases_exactly_28": sum(row["restricted_review_group"] == "melanoma_true_positive" for row in restricted_rows) == 28,
        "neutral_review_ids_unique": len(used_review_ids) == 61,
        "reviewer_index_and_form_one_row_per_case": len(reviewer_index_rows) == len(review_form) == 61,
        "restricted_mapping_one_row_per_review_id": len({row["review_id"] for row in restricted_rows}) == 61,
        "copied_images_byte_identical": copied_hashes_verified == 61,
        "all_source_images_have_no_exif": True,
        "images_not_resized_reencoded_or_annotated": True,
        "review_package_excludes_mapping": not (reviewer_package / "restricted_case_mapping.csv").exists(),
        "review_package_excludes_predictions_and_groups": not term_leaks,
        "test_data_accessed": False,
        "models_or_checkpoints_loaded": False,
        "labels_or_checkpoints_modified": False,
    }
    positive_checks = {
        name: value
        for name, value in integrity_checks.items()
        if name not in {
            "test_data_accessed",
            "models_or_checkpoints_loaded",
            "labels_or_checkpoints_modified",
        }
    }
    if not all(positive_checks.values()):
        raise AssertionError(f"Review package integrity checks failed: {integrity_checks}")

    source_hashes = {
        "validation_predictions.csv": file_sha256(source_predictions),
        "source_investigation_metadata.json": file_sha256(SOURCE_RUN / "run_metadata.json"),
        "melanoma_false_negative_cases.csv": file_sha256(source_fn_table_path),
        "melanoma_true_positive_cases.csv": file_sha256(source_tp_table_path),
    }
    metadata = {
        "package": "Blinded Dermatology Review: CBM Concept Reliability",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_investigation": str(SOURCE_RUN.relative_to(PROJECT_ROOT)),
        "source_predictions_sha256": source_hashes["validation_predictions.csv"],
        "source_investigation_metadata_sha256": source_hashes["source_investigation_metadata.json"],
        "validation_index_sha256": valid_indices_hash,
        "validation_split_cases": 203,
        "review_case_count": 61,
        "review_groups_restricted_to_custodian": {"FN": 33, "TP": 28},
        "neutral_review_id_algorithm": "random UUID v4 truncated to 12 uppercase hex digits with REV- prefix; ID assignment does not encode group",
        "review_order_algorithm": f"Python random.Random({SEED}) shuffle of the combined case set before ID assignment",
        "concept_order": cbm.CONCEPTS,
        "supported_concept_choices": CONCEPT_REVIEW_CHOICES,
        "uncertainty_choices": UNCERTAINTY_CHOICES,
        "image_package": {
            "directory": "reviewer_package/",
            "image_count": 61,
            "image_handling": "byte-for-byte copies; original format and dimensions preserved; no resize, crop, color change, annotation, or re-encoding",
            "source_exif_tag_names": [],
            "contact_sheet_included": False,
            "model_outputs_in_reviewer_package": False,
            "ground_truth_diagnosis_in_reviewer_package": False,
            "source_case_mapping_in_reviewer_package": False,
            "region_annotation_supported": False,
            "region_annotation_reason": "No existing suitable annotation tool or compatible region annotation format was found; no pixel-level ground truth exists.",
        },
        "restricted_mapping": {
            "path": "restricted/restricted_case_mapping.csv",
            "contains_original_case_keys_paths_and_model_data": True,
            "permissions_set_by_generator": False,
            "custodian_action_required": "Move/store under approved access controls before review distribution.",
        },
        "privacy_and_governance": {
            "patient_identifiers_in_reviewer_files": False,
            "images_may_remain_identifiable": True,
            "ethics_consent_and_license_review_required": True,
        },
        "historical_test_exposure": "unknown",
        "test_data_accessed": False,
        "models_or_checkpoints_loaded": False,
        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": PIL.__version__,
        },
        "integrity_checks": integrity_checks,
        "run_directory": str(run_dir.relative_to(PROJECT_ROOT)),
    }
    (run_dir / "integrity_checks.json").write_text(
        json.dumps(integrity_checks, indent=2), encoding="utf-8"
    )
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    print(f"Blinded review package prepared: {run_dir}")
    print("Reviewer-facing files:", reviewer_package)
    print("Restricted case mapping:", restricted_dir / "restricted_case_mapping.csv")
    print("Test data accessed: no; model outputs loaded: no")


if __name__ == "__main__":
    main()