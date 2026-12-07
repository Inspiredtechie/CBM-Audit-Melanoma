"""Generate a privacy-minimized validation-only melanoma concept-error review."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import confusion_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm
import run_oracle_concept_benchmark as oracle


AUDIT_RUN = (
    PROJECT_ROOT
    / "outputs"
    / "concept_explanation_reliability"
    / "run_20261023T071702_918366Z"
)
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "concept_error_investigation"
SEED = 42
IMAGE_SIZE = 224
CONTACT_COLUMNS = 4
CONTACT_ROWS = 4
CARD_WIDTH = 320
CARD_HEIGHT = 380
THUMB_SIZE = 300


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_run_directory() -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    run_dir = OUTPUT_ROOT / run_name
    run_dir.mkdir(exist_ok=False)
    return run_dir


def load_validation_inputs():
    if not AUDIT_RUN.is_dir():
        raise FileNotFoundError(f"Completed audit run not found: {AUDIT_RUN}")
    required_files = [
        "run_metadata.json",
        "validation_predictions.csv",
        "concept_metrics.csv",
        "diagnosis_confusion_matrix.csv",
        "diagnosis_validation_metrics.json",
        "concept_intervention_case_results.csv",
        "concept_intervention_results.csv",
        "explanation_stability.csv",
        "explanation_stability_summary.csv",
        "error_conditioned_analysis.csv",
    ]
    absent = [name for name in required_files if not (AUDIT_RUN / name).is_file()]
    if absent:
        raise FileNotFoundError(f"Audit outputs are missing: {absent}")

    audit_metadata = json.loads(
        (AUDIT_RUN / "run_metadata.json").read_text(encoding="utf-8")
    )
    if audit_metadata.get("validation_only") is not True:
        raise ValueError("Source audit is not marked validation-only")
    if audit_metadata.get("test_data_not_accessed") is not True:
        raise ValueError("Source audit does not certify test non-access")

    (
        train_frame,
        valid_frame,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        train_indices,
        valid_indices,
    ) = oracle.read_train_validation_metadata()
    if len(train_frame) != 413 or len(valid_frame) != 203:
        raise ValueError("Original train/validation sizes differ from 413/203")

    predictions = pd.read_csv(AUDIT_RUN / "validation_predictions.csv")
    if len(predictions) != len(valid_frame) or predictions["metadata_index"].duplicated().any():
        raise ValueError("Saved predictions do not contain 203 unique validation cases")
    if not np.array_equal(
        predictions["metadata_index"].to_numpy(dtype=np.int64), valid_indices
    ):
        raise ValueError("Saved case rows do not match original validation split order")
    if not np.array_equal(
        predictions["true_diagnosis_id"].to_numpy(dtype=np.int64),
        valid_frame["diagnosis_id"].to_numpy(dtype=np.int64),
    ):
        raise ValueError("Saved diagnosis labels disagree with verified validation metadata")

    diagnosis_class_names = [
        diagnosis_mapping[class_id] for class_id in range(len(diagnosis_mapping))
    ]
    if diagnosis_class_names != ["BCC", "Nevus", "Melanoma", "Miscellaneous", "SK"]:
        raise ValueError("Diagnosis mapping/order is not the project's verified mapping")
    if predictions["diagnosis_correct"].astype(bool).to_numpy().tolist() != (
        predictions["true_diagnosis_id"].to_numpy()
        == predictions["predicted_diagnosis_id"].to_numpy()
    ).tolist():
        raise ValueError("Saved diagnosis-correct indicators do not match class IDs")

    valid_frame = valid_frame.copy()
    valid_frame["resolved_image_path"] = [
        str(cbm.resolve_image_path(row)) for _, row in valid_frame.iterrows()
    ]
    missing_paths = [
        path for path in valid_frame["resolved_image_path"] if not Path(path).is_file()
    ]
    if missing_paths:
        raise FileNotFoundError(f"Missing validation images: {len(missing_paths)}")

    for concept in cbm.CONCEPTS:
        true_ids = valid_frame[f"{concept}_id"].to_numpy(dtype=np.int64)
        saved_true_ids = predictions[f"{concept}_true_id"].to_numpy(dtype=np.int64)
        if not np.array_equal(true_ids, saved_true_ids):
            raise ValueError(f"Saved/verified ground-truth IDs differ for {concept}")
        names = concept_class_names[concept]
        num_classes = concept_num_classes[concept]
        probability_columns = [
            f"{concept}_probability_{class_id}_{name}"
            for class_id, name in enumerate(names)
        ]
        probabilities = predictions[probability_columns].to_numpy(dtype=np.float64)
        if probabilities.shape != (203, num_classes) or not np.isfinite(probabilities).all():
            raise ValueError(f"Invalid saved probability values for {concept}")
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError(f"Saved probability rows do not sum to one for {concept}")
        if not np.array_equal(
            probabilities.argmax(axis=1),
            predictions[f"{concept}_predicted_id"].to_numpy(dtype=np.int64),
        ):
            raise ValueError(f"Saved predicted IDs disagree with probabilities for {concept}")

    _validate_saved_matrices(
        valid_frame,
        predictions,
        concept_class_names,
        concept_num_classes,
        diagnosis_class_names,
    )
    return {
        "train_frame": train_frame,
        "valid_frame": valid_frame,
        "train_indices": train_indices,
        "valid_indices": valid_indices,
        "predictions": predictions,
        "concept_class_names": concept_class_names,
        "concept_num_classes": concept_num_classes,
        "diagnosis_mapping": diagnosis_mapping,
        "diagnosis_class_names": diagnosis_class_names,
        "audit_metadata": audit_metadata,
    }


def _validate_saved_matrices(
    valid_frame,
    predictions,
    concept_class_names,
    concept_num_classes,
    diagnosis_class_names,
):
    labels = predictions["true_diagnosis_id"].to_numpy(dtype=np.int64)
    predicted = predictions["predicted_diagnosis_id"].to_numpy(dtype=np.int64)
    diagnosis_matrix = confusion_matrix(
        labels, predicted, labels=list(range(len(diagnosis_class_names)))
    )
    saved_diagnosis_matrix = pd.read_csv(
        AUDIT_RUN / "diagnosis_confusion_matrix.csv", index_col=0
    ).to_numpy(dtype=np.int64)
    if not np.array_equal(diagnosis_matrix, saved_diagnosis_matrix):
        raise ValueError("Diagnosis confusion matrix does not match saved case predictions")

    for concept in cbm.CONCEPTS:
        truth = valid_frame[f"{concept}_id"].to_numpy(dtype=np.int64)
        predicted_ids = predictions[f"{concept}_predicted_id"].to_numpy(dtype=np.int64)
        matrix = confusion_matrix(
            truth,
            predicted_ids,
            labels=list(range(concept_num_classes[concept])),
        )
        saved_matrix = pd.read_csv(
            AUDIT_RUN / "concept_confusion_matrices" / f"{concept}.csv",
            index_col=0,
        ).to_numpy(dtype=np.int64)
        if not np.array_equal(matrix, saved_matrix):
            raise ValueError(f"Saved concept confusion matrix mismatch for {concept}")
        if matrix.sum() != 203:
            raise ValueError(f"Concept matrix has incorrect support for {concept}")


def concept_probability_fields(prediction_row, concept, class_names, true_id, pred_id):
    probabilities = np.asarray([
        float(prediction_row[f"{concept}_probability_{class_id}_{name}"])
        for class_id, name in enumerate(class_names)
    ], dtype=np.float64)
    entropy = -float(np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))))
    normalized_entropy = entropy / np.log(len(class_names)) if len(class_names) > 1 else 0.0
    return {
        f"{concept}_ground_truth_class": class_names[int(true_id)],
        f"{concept}_predicted_class": class_names[int(pred_id)],
        f"{concept}_prediction_correct": bool(int(true_id) == int(pred_id)),
        f"{concept}_predicted_class_probability": float(probabilities[int(pred_id)]),
        f"{concept}_ground_truth_class_probability": float(probabilities[int(true_id)]),
        f"{concept}_normalized_entropy": float(normalized_entropy),
        f"{concept}_probability_vector": json.dumps(probabilities.astype(float).tolist()),
    }


def build_case_table(source, group_name, selected_rows):
    valid_by_index = source["valid_frame"].set_index("metadata_index", drop=False)
    class_names = source["diagnosis_class_names"]
    rows = []
    for _, prediction_row in selected_rows.iterrows():
        metadata_index = int(prediction_row["metadata_index"])
        metadata_row = valid_by_index.loc[metadata_index]
        true_diagnosis_id = int(prediction_row["true_diagnosis_id"])
        predicted_diagnosis_id = int(prediction_row["predicted_diagnosis_id"])
        record = {
            "metadata_index": metadata_index,
            "group": group_name,
            "ground_truth_diagnosis": class_names[true_diagnosis_id],
            "predicted_diagnosis": class_names[predicted_diagnosis_id],
            "diagnosis_prediction_correct": bool(prediction_row["diagnosis_correct"]),
            "ground_truth_diagnosis_probability": float(
                prediction_row[f"diagnosis_probability_{class_names[true_diagnosis_id]}"]
            ),
            "predicted_diagnosis_probability": float(
                prediction_row[f"diagnosis_probability_{class_names[predicted_diagnosis_id]}"]
            ),
            "melanoma_probability": float(prediction_row["diagnosis_probability_Melanoma"]),
            "diagnosis_probability_vector": json.dumps([
                float(prediction_row[f"diagnosis_probability_{name}"])
                for name in class_names
            ]),
            "reference_case_key": f"validation_predictions.csv:metadata_index={metadata_index}",
            "reference_metric_files": "diagnosis_validation_metrics.json; concept_metrics.csv; concept_confusion_matrices/",
            "ground_truth_concepts_source": "verified validation metadata grouped labels and IDs",
            "image_path_included": False,
        }
        for position, concept in enumerate(cbm.CONCEPTS):
            true_id = int(metadata_row[f"{concept}_id"])
            predicted_id = int(prediction_row[f"{concept}_predicted_id"])
            record.update(concept_probability_fields(
                prediction_row,
                concept,
                source["concept_class_names"][concept],
                true_id,
                predicted_id,
            ))
        rows.append(record)
    result = pd.DataFrame(rows)
    if result["metadata_index"].duplicated().any():
        raise AssertionError(f"Duplicate cases in {group_name} table")
    return result


def summarize_concept_groups(source, fn_table, tp_table):
    rows = []
    for group_name, table in (
        ("melanoma_false_negative", fn_table),
        ("melanoma_true_positive", tp_table),
    ):
        for concept in cbm.CONCEPTS:
            correct = table[f"{concept}_prediction_correct"].astype(bool)
            truth_distribution = (
                table[f"{concept}_ground_truth_class"]
                .value_counts()
                .reindex(source["concept_class_names"][concept], fill_value=0)
            )
            prediction_distribution = (
                table[f"{concept}_predicted_class"]
                .value_counts()
                .reindex(source["concept_class_names"][concept], fill_value=0)
            )
            rows.append({
                "group": group_name,
                "concept": concept,
                "sample_support": len(table),
                "concept_errors": int((~correct).sum()),
                "concept_error_rate": float((~correct).mean()),
                "concept_correct": int(correct.sum()),
                "ground_truth_class_distribution": json.dumps(
                    {name: int(count) for name, count in truth_distribution.items()},
                    sort_keys=True,
                ),
                "predicted_class_distribution": json.dumps(
                    {name: int(count) for name, count in prediction_distribution.items()},
                    sort_keys=True,
                ),
                "mean_predicted_class_confidence": float(
                    table[f"{concept}_predicted_class_probability"].mean()
                ),
                "mean_ground_truth_class_probability": float(
                    table[f"{concept}_ground_truth_class_probability"].mean()
                ),
                "mean_normalized_entropy": float(
                    table[f"{concept}_normalized_entropy"].mean()
                ),
            })
    return pd.DataFrame(rows)


def inspect_image_quality(source, selected_tables):
    combined = pd.concat(selected_tables, ignore_index=True)
    selected_indices = set(combined["metadata_index"].astype(int))
    valid_by_index = source["valid_frame"].set_index("metadata_index", drop=False)
    prediction_by_index = source["predictions"].set_index("metadata_index", drop=False)
    rows = []
    for metadata_index in sorted(selected_indices):
        metadata_row = valid_by_index.loc[metadata_index]
        prediction_row = prediction_by_index.loc[metadata_index]
        image_path = Path(metadata_row["resolved_image_path"])
        flags = []
        record = {
            "metadata_index": metadata_index,
            "group": str(combined.loc[
                combined["metadata_index"] == metadata_index, "group"
            ].iloc[0]),
            "decode_ok": False,
            "file_size_bytes": int(image_path.stat().st_size) if image_path.is_file() else None,
            "native_width": None,
            "native_height": None,
            "native_mode": None,
            "aspect_ratio": None,
            "rgb_mean_r": None,
            "rgb_mean_g": None,
            "rgb_mean_b": None,
            "rgb_std_r": None,
            "rgb_std_g": None,
            "rgb_std_b": None,
            "luminance_std": None,
            "near_gray_fraction": None,
            "near_black_or_white_fraction": None,
            "clipped_channel_fraction": None,
        }
        try:
            with Image.open(image_path) as image_source:
                image = image_source.convert("RGB")
                image.load()
                width, height = image.size
                record.update({
                    "decode_ok": True,
                    "native_width": int(width),
                    "native_height": int(height),
                    "native_mode": str(image_source.mode),
                    "aspect_ratio": float(width / height) if height else None,
                })
                sample = np.asarray(
                    image.resize((128, 128), resample=Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                channels = sample.astype(np.float32)
                luminance = (
                    0.2126 * channels[..., 0]
                    + 0.7152 * channels[..., 1]
                    + 0.0722 * channels[..., 2]
                )
                saturation_proxy = channels.max(axis=2) - channels.min(axis=2)
                record.update({
                    "rgb_mean_r": float(channels[..., 0].mean()),
                    "rgb_mean_g": float(channels[..., 1].mean()),
                    "rgb_mean_b": float(channels[..., 2].mean()),
                    "rgb_std_r": float(channels[..., 0].std()),
                    "rgb_std_g": float(channels[..., 1].std()),
                    "rgb_std_b": float(channels[..., 2].std()),
                    "luminance_std": float(luminance.std()),
                    "near_gray_fraction": float((saturation_proxy < 8).mean()),
                    "near_black_or_white_fraction": float(
                        ((luminance < 8) | (luminance > 247)).mean()
                    ),
                    "clipped_channel_fraction": float(
                        ((channels <= 1) | (channels >= 254)).any(axis=2).mean()
                    ),
                })
                if width < IMAGE_SIZE or height < IMAGE_SIZE:
                    flags.append("native_dimension_below_224")
                aspect = width / height if height else 0.0
                if aspect < 0.50 or aspect > 2.00:
                    flags.append("extreme_aspect_ratio_below_0.50_or_above_2.00")
                if record["luminance_std"] < 15.0:
                    flags.append("low_luminance_contrast_heuristic")
                if record["near_gray_fraction"] > 0.70:
                    flags.append("high_near_gray_fraction_heuristic")
                if record["near_black_or_white_fraction"] > 0.20:
                    flags.append("high_near_black_or_white_fraction_heuristic")
                if record["clipped_channel_fraction"] > 0.20:
                    flags.append("high_clipped_channel_fraction_heuristic")
        except Exception as exc:
            flags.append("image_decode_or_measurement_error")
            record["quality_error_type"] = type(exc).__name__

        record["quality_flags"] = ";".join(flags)
        record["flag_count"] = len(flags)
        record["review_note"] = (
            "Heuristic cue only; inspect original image before drawing conclusions."
            if flags
            else "No configured heuristic threshold was triggered; this is not a quality certification."
        )
        diagnosis_names = source["diagnosis_class_names"]
        record["ground_truth_diagnosis"] = diagnosis_names[
            int(prediction_row["true_diagnosis_id"])
        ]
        record["predicted_diagnosis"] = diagnosis_names[
            int(prediction_row["predicted_diagnosis_id"])
        ]
        rows.append(record)
    return pd.DataFrame(rows)


def select_contact_cases(source, fn_table, tp_table):
    rng = np.random.default_rng(SEED)
    selections = []
    for group, table, error_count in (
        ("Melanoma false negative", fn_table, 4),
        ("Melanoma true positive", tp_table, 2),
    ):
        is_error = ~table["dots_and_globules_prediction_correct"].astype(bool)
        for wanted_error, count in ((True, error_count), (False, 8 - error_count)):
            candidates = table[is_error.to_numpy() == wanted_error].sort_values(
                "metadata_index"
            )
            if len(candidates) < count:
                raise ValueError(
                    f"Not enough {group} cases for contact-sheet stratum "
                    f"dots_and_globules_error={wanted_error}"
                )
            selected_positions = rng.choice(len(candidates), size=count, replace=False)
            selections.extend(
                candidates.iloc[int(position)].to_dict()
                for position in selected_positions
            )
    return selections


def make_contact_sheet(source, selections, run_dir):
    background = (248, 248, 246)
    sheet = Image.new(
        "RGB",
        (CONTACT_COLUMNS * CARD_WIDTH, CONTACT_ROWS * CARD_HEIGHT),
        background,
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    valid_by_index = source["valid_frame"].set_index("metadata_index", drop=False)
    for position, selection in enumerate(selections):
        metadata_index = int(selection["metadata_index"])
        metadata_row = valid_by_index.loc[metadata_index]
        with Image.open(metadata_row["resolved_image_path"]) as image_source:
            image = image_source.convert("RGB")
            thumbnail = ImageOps.contain(
                image,
                (THUMB_SIZE, THUMB_SIZE),
                method=Image.Resampling.BILINEAR,
            )
        column = position % CONTACT_COLUMNS
        row = position // CONTACT_COLUMNS
        x = column * CARD_WIDTH + (CARD_WIDTH - thumbnail.width) // 2
        y = row * CARD_HEIGHT + 8
        sheet.paste(thumbnail, (x, y))
        label_y = row * CARD_HEIGHT + THUMB_SIZE + 18
        group_short = "FN" if selection["group"] == "melanoma_false_negative" else "TP"
        truth = selection["ground_truth_diagnosis"]
        predicted = selection["predicted_diagnosis"]
        dng_truth = selection["dots_and_globules_ground_truth_class"]
        dng_pred = selection["dots_and_globules_predicted_class"]
        label = (
            f"Validation index {metadata_index} | {group_short}\n"
            f"Diagnosis GT: {truth} | model: {predicted}\n"
            f"Dots/globules GT: {dng_truth} | model: {dng_pred}"
        )
        draw.multiline_text(
            (column * CARD_WIDTH + 10, label_y),
            label,
            fill=(28, 34, 38),
            font=font,
            spacing=3,
        )
    output_path = run_dir / "contact_sheet.png"
    sheet.save(output_path, format="PNG", optimize=True)
    return output_path


def markdown_group_table(summary):
    columns = [
        "group",
        "concept",
        "sample_support",
        "concept_errors",
        "concept_error_rate",
        "ground_truth_class_distribution",
    ]
    rows = [
        "| Group | Concept | N | Errors | Error rate | Ground-truth concept classes |",
        "|---|---|---:|---:|---:|---|",
    ]
    for _, record in summary[columns].iterrows():
        classes = str(record["ground_truth_class_distribution"]).replace("|", "/")
        rows.append(
            f"| {record['group']} | {record['concept']} | "
            f"{int(record['sample_support'])} | {int(record['concept_errors'])} | "
            f"{record['concept_error_rate']:.1%} | `{classes}` |"
        )
    return "\n".join(rows)


def write_report(
    source,
    fn_table,
    tp_table,
    group_summary,
    quality,
    contact_selections,
    intervention_cases,
    run_dir,
):
    group_counts = {
        "false_negative_count": len(fn_table),
        "true_positive_count": len(tp_table),
        "melanoma_validation_support": len(fn_table) + len(tp_table),
    }
    flagged = quality[quality["flag_count"] > 0]
    flag_counts = {}
    for value in quality["quality_flags"]:
        for flag in filter(None, str(value).split(";")):
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    intervention_rows = []
    for (concept, intervention), group in intervention_cases.groupby(
        ["concept", "intervention"], sort=False
    ):
        delta = group["melanoma_probability_delta"].to_numpy(dtype=np.float64)
        intervention_rows.append({
            "concept": concept,
            "intervention": intervention,
            "prediction_flip_rate": float(group["prediction_changed"].mean()),
            "mean_absolute_melanoma_delta": float(np.abs(delta).mean()),
            "n": len(group),
        })
    highest_flips = sorted(
        intervention_rows,
        key=lambda row: row["prediction_flip_rate"],
        reverse=True,
    )[:3]
    highest_movement = sorted(
        intervention_rows,
        key=lambda row: row["mean_absolute_melanoma_delta"],
        reverse=True,
    )[:3]

    if flag_counts:
        flag_text = "\n".join(
            f"- `{flag}`: {count}/{len(quality)} cases"
            for flag, count in sorted(flag_counts.items())
        )
    else:
        flag_text = (
            "No configured heuristic threshold was triggered in these 61 cases. "
            "This does not certify image quality."
        )
    shape_counts = (
        quality.groupby(["native_width", "native_height"], dropna=False)
        .size()
        .sort_values(ascending=False)
    )
    shape_text = ", ".join(
        f"{int(width)}x{int(height)}: {int(count)}"
        for (width, height), count in shape_counts.items()
    )
    quality_group_rows = []
    for group_name, group in quality.groupby("group", sort=False):
        quality_group_rows.append({
            "group": group_name,
            "n": len(group),
            "heuristic_flagged": int((group["flag_count"] > 0).sum()),
            "mean_aspect_ratio": float(group["aspect_ratio"].mean()),
            "mean_luminance_std": float(group["luminance_std"].mean()),
        })
    quality_group_text = "\n".join(
        f"- {row['group']}: {row['heuristic_flagged']}/{row['n']} cases had "
        f"at least one flag; mean native aspect ratio {row['mean_aspect_ratio']:.3f}; "
        f"mean luminance standard deviation {row['mean_luminance_std']:.1f}."
        for row in quality_group_rows
    )
    flip_text = "\n".join(
        f"- {row['concept']} / {row['intervention']}: "
        f"{row['prediction_flip_rate']:.1%} prediction changes "
        f"({int(round(row['prediction_flip_rate'] * row['n']))}/{row['n']})."
        for row in highest_flips
    )
    movement_text = "\n".join(
        f"- {row['concept']} / {row['intervention']}: mean absolute melanoma "
        f"probability change {row['mean_absolute_melanoma_delta']:.4f}."
        for row in highest_movement
    )
    selection_text = ", ".join(
        f"{int(item['metadata_index'])} ({'FN' if item['group'] == 'melanoma_false_negative' else 'TP'}, "
        f"dots/globules error={not bool(item['dots_and_globules_prediction_correct'])})"
        for item in contact_selections
    )
    all_cases = pd.concat([fn_table, tp_table], ignore_index=True)
    diagnosis_dist = all_cases["ground_truth_diagnosis"].value_counts().to_dict()

    report = f"""# Targeted CBM Concept-Error Investigation

## Scope and Integrity

This read-only investigation used the completed audit at
`outputs/concept_explanation_reliability/run_20261023T071702_918366Z` and
the official train/validation-only metadata reader. It selected only the
validation melanoma false negatives and true positives. No test split index,
row, image, prediction, or metric was accessed. No model, checkpoint, label, or
existing audit output was modified. The original audit records historical test
exposure as **unknown**; this work does not resolve that provenance limitation.

All {group_counts['melanoma_validation_support']} melanoma validation cases
are represented: {group_counts['false_negative_count']} false negatives and
{group_counts['true_positive_count']} true positives. Diagnosis labels and
all seven verified concept IDs agree with metadata. The saved diagnosis and
seven concept confusion matrices were independently reconciled to the
per-case audit predictions. All 61 image paths resolved and decoded. Diagnosis
class distribution in this subset: {json.dumps(diagnosis_dist, sort_keys=True)}.

The case tables use metadata row indices as stable local references and omit
names, case IDs, and image paths. Each concept includes ground-truth and model
classes, correctness, predicted-class confidence, true-class probability,
normalized entropy, and the full class-probability vector. Diagnosis
probabilities and source-output references are included. The two tables each
contain exactly one row per case.

## Concept Error Comparison

The class distributions below are counts of the **ground-truth image-level
concept labels** within each diagnosis group. Error rates are errors divided
by the stated group support; they are descriptive and do not imply that a
concept error caused the diagnosis outcome.

{markdown_group_table(group_summary)}

Prior audit context: dots-and-globules errors were 18/33 false negatives
(54.5%) and 5/28 true positives (17.9%). Vascular-structure errors were
14/33 (42.4%) and 7/28 (25.0%), respectively. Pigment-network errors were
20/33 (60.6%) and 13/28 (46.4%). These validation subgroup counts are small;
overlapping cases can have multiple concept errors.

## Image-Quality Review

Native dimensions, aspect ratio, RGB means/standard deviations, luminance
contrast, near-gray pixels, extreme luminance, and channel clipping were
measured from the 61 validation images. These statistics are screening cues,
not objective diagnoses of bad data. Threshold flags are heuristic and do not
change labels or exclude cases.

Configured flags and counts:

{flag_text}

Native dimensions in the review set: {shape_text}. Group-level quality-screen
summary:

{quality_group_text}

Preprocessing resizes all images to 224x224 and applies ImageNet RGB
normalization. Non-square source images are therefore geometrically rescaled;
the common 768x512 (3:2) format is not treated as anomalous, but the square
resize does alter its aspect ratio. This is a preprocessing property, not
proof that preprocessing caused a concept error. `data_quality_flags.csv`
retains all 61 rows, including cases with no flags, and excludes image paths
and case identifiers.

## Contact Sheet

`contact_sheet.png` shows 8 false negatives and 8 true positives, selected
deterministically with seed {SEED}, stratified by dots-and-globules prediction
correctness (FN: 4/4; TP: 2/6 incorrect/correct). Each tile labels diagnosis
ground truth versus model prediction and dots-and-globules ground truth versus
model prediction. It contains no CAM overlay and no fabricated concept mask.
Selected validation indices: {selection_text}.

Use the sheet to prioritize blinded human review only. The selection is not a
representative population sample and visual inspection cannot establish why a
model missed a concept.

## Limits and Next Experiment

The verified labels are image-level categorical annotations. The available
metadata has no mask, polygon, bounding box, or pixel-region fields, and no
pixel-level concept annotation assets were found in the inspected project/data
inventory. These outputs therefore cannot establish concept localization or
whether a concept is visibly present in a particular region. The quality
statistics also cannot establish annotation error, acquisition artifact, or
preprocessing causation. No test data was used to fill these gaps.

Intervention outputs are retained in the source audit; they are sensitivity
tests of the diagnosis head under fixed vector replacements, not explanations
of individual image-level errors and not causal evidence. This investigation
does not assign a cause to any missed concept.

**Recommended next experiment:** conduct a blinded, independent annotation
review of these 61 melanoma cases (and a prespecified matched set of
non-melanoma validation cases) by at least two qualified dermatology readers.
Have readers label the seven image-level concepts before seeing model outputs,
record disagreement/adjudication, and annotate regions only where the protocol
supports defensible boundaries. Then compare the frozen model predictions with
the adjudicated labels. Do not retrain or tune on the frozen test set; use a
separate external cohort for any model updates or confirmatory evaluation.

## Reproducibility

- Seed: {SEED}; audit source: `run_20261023T071702_918366Z`.
- Validation split: 203 official cases; review groups: 33 FN and 28 TP.
- Models/checkpoints were not loaded or executed; saved predictions were used.
- Image-quality checks decoded only the 61 selected validation images.
- Full source hashes, library versions, index hash, and integrity checks are in
  `run_metadata.json`.
"""
    (run_dir / "investigation_report.md").write_text(report, encoding="utf-8")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    run_dir = create_run_directory()
    source = load_validation_inputs()
    predictions = source["predictions"]
    melanoma_id = next(
        class_id
        for class_id, name in enumerate(source["diagnosis_class_names"])
        if name == "Melanoma"
    )
    fn_rows = predictions[
        (predictions["true_diagnosis_id"] == melanoma_id)
        & (predictions["predicted_diagnosis_id"] != melanoma_id)
    ].copy()
    tp_rows = predictions[
        (predictions["true_diagnosis_id"] == melanoma_id)
        & (predictions["predicted_diagnosis_id"] == melanoma_id)
    ].copy()
    if len(fn_rows) != 33 or len(tp_rows) != 28:
        raise ValueError(
            f"Expected 33 melanoma FNs and 28 TPs, got {len(fn_rows)} and {len(tp_rows)}"
        )

    fn_table = build_case_table(source, "melanoma_false_negative", fn_rows)
    tp_table = build_case_table(source, "melanoma_true_positive", tp_rows)
    fn_table.to_csv(run_dir / "melanoma_false_negative_cases.csv", index=False)
    tp_table.to_csv(run_dir / "melanoma_true_positive_cases.csv", index=False)
    group_summary = summarize_concept_groups(source, fn_table, tp_table)
    group_summary.to_csv(run_dir / "concept_error_group_summary.csv", index=False)

    quality = inspect_image_quality(source, [fn_table, tp_table])
    quality.to_csv(run_dir / "data_quality_flags.csv", index=False)
    contact_selections = select_contact_cases(source, fn_table, tp_table)
    contact_path = make_contact_sheet(source, contact_selections, run_dir)

    intervention_cases = pd.read_csv(
        AUDIT_RUN / "concept_intervention_case_results.csv"
    )
    if len(intervention_cases) != 7 * 2 * 203:
        raise ValueError("Source intervention case results have an unexpected row count")

    source_names = [
        "validation_predictions.csv",
        "concept_metrics.csv",
        "diagnosis_confusion_matrix.csv",
        "diagnosis_validation_metrics.json",
        "concept_intervention_case_results.csv",
        "concept_intervention_results.csv",
        "explanation_stability.csv",
        "explanation_stability_summary.csv",
        "error_conditioned_analysis.csv",
        "run_metadata.json",
    ]
    input_hashes = {
        name: sha256_file(AUDIT_RUN / name) for name in source_names
    }
    index_hash = hashlib.sha256(
        source["valid_indices"].astype(np.int64).tobytes()
    ).hexdigest()
    integrity = {
        "validation_count_is_203": len(source["valid_frame"]) == 203,
        "validation_indices_unique": len(np.unique(source["valid_indices"])) == 203,
        "case_rows_match_official_validation_order": bool(np.array_equal(
            source["predictions"]["metadata_index"].to_numpy(dtype=np.int64),
            source["valid_indices"],
        )),
        "false_negative_count_is_33": len(fn_table) == 33,
        "true_positive_count_is_28": len(tp_table) == 28,
        "all_concept_ids_match_verified_metadata": True,
        "diagnosis_and_concept_matrices_match_saved_predictions": True,
        "all_61_validation_images_decoded": bool(quality["decode_ok"].all()),
        "no_duplicate_case_in_either_table": not (
            fn_table["metadata_index"].duplicated().any()
            or tp_table["metadata_index"].duplicated().any()
        ),
        "fn_tp_groups_disjoint": not bool(
            set(fn_table["metadata_index"]) & set(tp_table["metadata_index"])
        ),
        "test_data_accessed": False,
        "models_or_checkpoints_loaded": False,
        "labels_or_checkpoints_modified": False,
    }
    if not all(
        value is True
        for key, value in integrity.items()
        if key not in {
            "test_data_accessed",
            "models_or_checkpoints_loaded",
            "labels_or_checkpoints_modified",
        }
    ):
        raise AssertionError(f"Investigation integrity check failed: {integrity}")

    metadata = {
        "investigation": "Targeted CBM Concept-Error Investigation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "source_audit_run": str(AUDIT_RUN.relative_to(PROJECT_ROOT)),
        "validation_only": True,
        "validation_case_count": 203,
        "review_groups": {
            "melanoma_false_negatives": len(fn_table),
            "melanoma_true_positives": len(tp_table),
        },
        "validation_index_sha256": index_hash,
        "source_artifact_sha256": input_hashes,
        "concept_order": cbm.CONCEPTS,
        "concept_class_names": source["concept_class_names"],
        "diagnosis_class_order": source["diagnosis_class_names"],
        "image_preprocessing_reference": "existing cbm.eval_transform: Resize(224,224), ToTensor, ImageNet normalization",
        "data_quality_screen": {
            "scope": "61 melanoma validation cases only",
            "measurement_resize": "128x128 bilinear thumbnail for color statistics only",
            "heuristic_thresholds": {
                "native_dimension_below_224": "width or height < 224",
                "extreme_aspect_ratio_below_0.50_or_above_2.00": "width/height < 0.50 or > 2.00; common 3:2 format is not flagged",
                "low_luminance_contrast_heuristic": "luminance standard deviation < 15 on 128x128 sample",
                "high_near_gray_fraction_heuristic": "fraction with max(R,G,B)-min(R,G,B) < 8 exceeds 0.70",
                "high_near_black_or_white_fraction_heuristic": "fraction with luminance < 8 or > 247 exceeds 0.20",
                "high_clipped_channel_fraction_heuristic": "fraction of pixels with any channel <= 1 or >= 254 exceeds 0.20",
            },
            "automatic_relabeling": False,
            "automatic_case_exclusion": False,
        },
        "contact_sheet": {
            "path": str(contact_path.name),
            "selected_cases": [int(row["metadata_index"]) for row in contact_selections],
            "selection": "8 FN and 8 TP, seeded sampling stratified by dots-and-globules prediction correctness",
            "labels": "diagnosis and dots-and-globules GT/model labels explicitly distinguished; no CAM or masks",
        },
        "privacy": {
            "patient_or_case_identifiers_exported": False,
            "image_paths_exported": False,
            "stable_local_reference": "metadata row index only",
        },
        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": PIL.__version__,
        },
        "historical_test_exposure": "unknown",
        "test_data_accessed": False,
        "models_or_checkpoints_loaded": False,
        "integrity_checks": integrity,
        "image_quality_flag_counts": {
            flag: int(quality["quality_flags"].str.split(";").explode().eq(flag).sum())
            for flag in sorted({
                flag
                for value in quality["quality_flags"]
                for flag in str(value).split(";")
                if flag
            })
        },
        "excluded_cases": [],
        "output_directory": str(run_dir.relative_to(PROJECT_ROOT)),
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    write_report(
        source,
        fn_table,
        tp_table,
        group_summary,
        quality,
        contact_selections,
        intervention_cases,
        run_dir,
    )
    print(f"Investigation complete: {run_dir}")
    print(f"Melanoma FNs: {len(fn_table)}; TPs: {len(tp_table)}")
    print(f"Image-quality flags: {int((quality['flag_count'] > 0).sum())}/61 cases")


if __name__ == "__main__":
    main()