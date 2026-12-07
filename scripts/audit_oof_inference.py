"""
Read-only audit: compare saved out-of-fold (OOF) concept probabilities with
the selected full-training concept checkpoint's probabilities on the same
training images.

Run from the project root:
    python scripts\audit_oof_inference.py

Writes only to outputs\oof_inference_audit\; does not modify model artifacts.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Ensure sibling script imports work when invoked from the project root.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm  # reuse the project's verified loading/model logic


AUDIT_DIR = PROJECT_ROOT / "outputs" / "oof_inference_audit"
OOF_PATH = PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "oof_concept_probabilities.npz"
CONCEPT_CKPT_PATH = (
    PROJECT_ROOT / "outputs" / "concept_predictor" / "best_concept_predictor.pth"
)


def check_probability_matrix(name, arr, expected_rows, expected_cols):
    if arr.shape != (expected_rows, expected_cols):
        raise ValueError(
            f"{name} has shape {arr.shape}; expected {(expected_rows, expected_cols)}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinity")
    if (arr < -1e-6).any() or (arr > 1.0 + 1e-6).any():
        raise ValueError(f"{name} contains values outside [0, 1]")


def main():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {cbm.DEVICE}")
    print(f"Audit output: {AUDIT_DIR}")

    (
        splits,
        concept_class_names,
        concept_num_classes,
        _diagnosis_mapping,
        checkpoint_from_validator,
    ) = cbm.load_and_validate_project()

    train_frame = splits["train"].copy()
    expected_metadata_indices = train_frame["metadata_index"].to_numpy(dtype=np.int64)

    if not OOF_PATH.is_file():
        raise FileNotFoundError(f"OOF artifact not found: {OOF_PATH}")
    with np.load(OOF_PATH, allow_pickle=False) as archive:
        required_keys = {"features", "metadata_indices", "fold_assignments", "concepts"}
        missing = required_keys - set(archive.files)
        if missing:
            raise ValueError(f"OOF archive is missing keys: {sorted(missing)}")
        oof_features = archive["features"].astype(np.float32, copy=True)
        oof_indices = archive["metadata_indices"].astype(np.int64, copy=True)
        fold_assignments = archive["fold_assignments"].copy()
        saved_concepts = archive["concepts"].tolist()

    if saved_concepts != cbm.CONCEPTS:
        raise ValueError(
            f"OOF concept order mismatch. Saved={saved_concepts}, expected={cbm.CONCEPTS}"
        )
    if not np.array_equal(oof_indices, expected_metadata_indices):
        raise ValueError(
            "OOF metadata indices do not exactly match the current training split order. "
            "Stopping to avoid comparing mismatched rows."
        )
    if len(np.unique(oof_indices)) != len(oof_indices):
        raise ValueError("Duplicate metadata indices in OOF artifact")
    if len(fold_assignments) != len(oof_indices):
        raise ValueError("Fold assignment count does not match OOF rows")

    feature_dim = sum(concept_num_classes[c] for c in cbm.CONCEPTS)
    check_probability_matrix("OOF features", oof_features, len(train_frame), feature_dim)

    # Confirm each probability block sums to one.
    offset = 0
    for concept in cbm.CONCEPTS:
        width = concept_num_classes[concept]
        block = oof_features[:, offset:offset + width]
        if not np.allclose(block.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError(f"OOF probability block does not sum to one: {concept}")
        offset += width

    # Use deterministic evaluation preprocessing for the selected checkpoint.
    dataset = cbm.Derm7ptConceptDataset(train_frame, cbm.eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=cbm.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=cbm.DEVICE.type == "cuda",
    )

    # The loader order is the metadata order; assert that before comparing.
    loaded_indices = train_frame["metadata_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(loaded_indices, oof_indices):
        raise ValueError("Loader frame order and OOF row order differ")

    selected_ckpt = torch.load(
        CONCEPT_CKPT_PATH, map_location="cpu", weights_only=True
    )
    if selected_ckpt.get("concepts") != cbm.CONCEPTS:
        raise ValueError("Selected checkpoint concept order does not match")
    if selected_ckpt.get("class_names") != concept_class_names:
        raise ValueError("Selected checkpoint class labels do not match verified metadata")
    if selected_ckpt.get("num_classes") != concept_num_classes:
        raise ValueError("Selected checkpoint concept output sizes do not match")

    model = cbm.SevenConceptResNet18(concept_num_classes, pretrained=False)
    model.load_state_dict(selected_ckpt["model_state_dict"], strict=True)
    model = model.to(cbm.DEVICE)
    selected_features = cbm.concept_probabilities(
        model, loader, concept_num_classes, feature_dim
    )
    del model
    if cbm.DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    check_probability_matrix(
        "Selected-checkpoint training-image features",
        selected_features,
        len(train_frame),
        feature_dim,
    )

    # Per-concept metrics and per-class probability summaries.
    concept_rows = []
    feature_rows = []
    offset = 0
    for concept in cbm.CONCEPTS:
        width = concept_num_classes[concept]
        oof_block = oof_features[:, offset:offset + width]
        selected_block = selected_features[:, offset:offset + width]
        diff = selected_block - oof_block
        oof_argmax = oof_block.argmax(axis=1)
        selected_argmax = selected_block.argmax(axis=1)

        concept_rows.append({
            "concept": concept,
            "n_classes": width,
            "mean_absolute_probability_difference": float(np.abs(diff).mean()),
            "root_mean_squared_probability_difference": float(np.sqrt(np.mean(diff ** 2))),
            "max_absolute_probability_difference": float(np.abs(diff).max()),
            "argmax_agreement_rate": float((oof_argmax == selected_argmax).mean()),
            "oof_mean_max_probability": float(oof_block.max(axis=1).mean()),
            "selected_mean_max_probability": float(selected_block.max(axis=1).mean()),
            "oof_mean_entropy": float(
                (-(oof_block * np.log(np.clip(oof_block, 1e-12, 1.0))).sum(axis=1)).mean()
            ),
            "selected_mean_entropy": float(
                (-(selected_block * np.log(np.clip(selected_block, 1e-12, 1.0))).sum(axis=1)).mean()
            ),
        })

        for class_id, class_name in enumerate(concept_class_names[concept]):
            feature_rows.append({
                "concept": concept,
                "class_id": class_id,
                "class_name": class_name,
                "oof_mean_probability": float(oof_block[:, class_id].mean()),
                "selected_mean_probability": float(selected_block[:, class_id].mean()),
                "oof_std_probability": float(oof_block[:, class_id].std()),
                "selected_std_probability": float(selected_block[:, class_id].std()),
                "mean_absolute_difference": float(np.abs(diff[:, class_id]).mean()),
                "mean_signed_difference_selected_minus_oof": float(diff[:, class_id].mean()),
            })
        offset += width

    concept_summary = pd.DataFrame(concept_rows)
    feature_summary = pd.DataFrame(feature_rows)
    concept_summary.to_csv(AUDIT_DIR / "concept_comparison_summary.csv", index=False)
    feature_summary.to_csv(AUDIT_DIR / "class_probability_summary.csv", index=False)

    row_summary = pd.DataFrame({
        "metadata_index": oof_indices,
        "fold": fold_assignments,
        "oof_max_probability_mean_across_concepts": [
            np.mean([
                oof_features[i, sum(concept_num_classes[c] for c in cbm.CONCEPTS[:j]):
                              sum(concept_num_classes[c] for c in cbm.CONCEPTS[:j+1])].max()
                for j in range(len(cbm.CONCEPTS))
            ])
            for i in range(len(oof_indices))
        ],
        "selected_max_probability_mean_across_concepts": [
            np.mean([
                selected_features[i, sum(concept_num_classes[c] for c in cbm.CONCEPTS[:j]):
                                  sum(concept_num_classes[c] for c in cbm.CONCEPTS[:j+1])].max()
                for j in range(len(cbm.CONCEPTS))
            ])
            for i in range(len(oof_indices))
        ],
        "mean_absolute_difference_across_19_features": np.abs(
            selected_features - oof_features
        ).mean(axis=1),
        "argmax_agreement_across_concept_heads": [
            np.mean([
                oof_features[i, sum(concept_num_classes[c] for c in cbm.CONCEPTS[:j]):
                             sum(concept_num_classes[c] for c in cbm.CONCEPTS[:j+1])].argmax()
                ==
                selected_features[i, sum(concept_num_classes[c] for c in cbm.CONCEPTS[:j]):
                                  sum(concept_num_classes[c] for c in cbm.CONCEPTS[:j+1])].argmax()
                for j in range(len(cbm.CONCEPTS))
            ])
            for i in range(len(oof_indices))
        ],
    })
    row_summary.to_csv(AUDIT_DIR / "per_training_case_comparison.csv", index=False)

    np.savez_compressed(
        AUDIT_DIR / "selected_checkpoint_train_features.npz",
        features=selected_features.astype(np.float32),
        metadata_indices=oof_indices,
        concepts=np.asarray(cbm.CONCEPTS),
    )

    report = {
        "purpose": "Compare OOF features and selected-checkpoint predictions on the same training images.",
        "selected_concept_checkpoint_epoch": int(selected_ckpt["epoch"]),
        "n_training_cases": int(len(train_frame)),
        "n_features": int(feature_dim),
        "concept_order": cbm.CONCEPTS,
        "metadata_indices_match": True,
        "selected_checkpoint_predictions_use_eval_transform": True,
        "warning": (
            "This is a descriptive audit, not proof that feature differences caused weaker "
            "diagnosis performance. OOF and selected-checkpoint predictions come from "
            "different fitted models; selected checkpoint has seen these training images."
        ),
        "overall_mean_absolute_probability_difference": float(
            np.abs(selected_features - oof_features).mean()
        ),
        "overall_root_mean_squared_probability_difference": float(
            np.sqrt(np.mean((selected_features - oof_features) ** 2))
        ),
        "overall_argmax_agreement_rate_across_concept_heads": float(
            row_summary["argmax_agreement_across_concept_heads"].mean()
        ),
        "files": [
            "concept_comparison_summary.csv",
            "class_probability_summary.csv",
            "per_training_case_comparison.csv",
            "selected_checkpoint_train_features.npz",
        ],
    }
    (AUDIT_DIR / "audit_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\n=== OOF vs selected-checkpoint audit ===")
    print(f"Cases: {len(train_frame)} | features: {feature_dim}")
    print(f"Selected checkpoint epoch: {selected_ckpt['epoch']}")
    print(f"Overall mean absolute probability difference: {report['overall_mean_absolute_probability_difference']:.6f}")
    print(f"Overall RMSE: {report['overall_root_mean_squared_probability_difference']:.6f}")
    print(f"Mean argmax agreement across concept heads: {report['overall_argmax_agreement_rate_across_concept_heads']:.4f}")
    print("\nPer-concept summary:")
    print(concept_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nAudit completed. Outputs saved to: {AUDIT_DIR}")


if __name__ == "__main__":
    main()
