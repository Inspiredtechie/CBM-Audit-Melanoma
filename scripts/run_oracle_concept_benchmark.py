r"""Train and evaluate a diagnosis head using verified ground-truth concepts.

Run from the project root:
    python scripts\run_oracle_concept_benchmark.py

This is an oracle-input diagnostic benchmark, not a deployable CBM evaluation.
Only the original training and validation metadata rows are loaded; test data
is never read or evaluated.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_cbm_diagnosis as cbm


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "oracle_concept_benchmark"
DIAGNOSIS_MAPPING_PATH = (
    PROJECT_ROOT / "outputs" / "cbm_diagnosis" / "diagnosis_class_mapping.json"
)

HISTORICAL_RESULTS = {
    "experiment_a_original_head_selected_concept_checkpoint": {
        "accuracy": 0.581281,
        "macro_f1": 0.426913,
        "melanoma_recall": 0.459016,
    },
    "experiment_b_original_head_fold_averaged_concept_probabilities": {
        "accuracy": 0.571429,
        "macro_f1": 0.389286,
        "melanoma_recall": 0.508197,
    },
    "experiment_c_new_oof_head_fold_specific_validation_mean": {
        "accuracy": 0.542857,
        "macro_f1": 0.412292,
        "melanoma_recall": 0.475410,
    },
}

README = """# Oracle Concept Benchmark for Diagnosis

## Protocol

This diagnostic experiment trains a fresh five-class diagnosis head using
19-dimensional one-hot features made from the verified ground-truth labels of
the seven Derm7pt concepts. It uses the original 413-case training split and
203-case validation split. Diagnosis-head architecture, optimizer, class
weights, seed, epoch limit, patience, and validation-macro-F1 checkpoint
selection follow the existing CBM diagnosis training conventions. No test
images or labels are loaded or used.

## Interpretation and limitations

This is an **oracle-input, upper-bound-style diagnostic benchmark**, not a
deployable model or a fair estimate of deployed CBM performance. Oracle inputs
are ground-truth categorical concept labels encoded as one-hot blocks, while
the deployed CBM consumes imperfect predicted concept probabilities. Their
input distributions differ. Therefore oracle validation performance must not
be presented as expected deployed performance or as evidence that deployment
will achieve the same result.

The historical predicted-concept results in
`oracle_diagnostic_comparison.json` are fixed references and are not recomputed
by this experiment. Validation diagnosis labels are used only for validation
metrics and checkpoint selection; they are never part of the input features.
"""


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")


def read_train_validation_metadata():
    """Read only metadata rows identified by the original train/validation splits."""
    require_file(cbm.METADATA_PATH, "Verified metadata")
    train_indices = cbm.read_split_indices(
        cbm.SPLIT_FILES["train"], cbm.EXPECTED_SPLIT_SIZES["train"]
    ).astype(np.int64)
    valid_indices = cbm.read_split_indices(
        cbm.SPLIT_FILES["valid"], cbm.EXPECTED_SPLIT_SIZES["valid"]
    ).astype(np.int64)
    if len(train_indices) != 413 or len(valid_indices) != 203:
        raise ValueError("Expected the original 413/203 train/validation split")
    if len(np.unique(train_indices)) != len(train_indices):
        raise ValueError("Training split contains duplicate metadata indices")
    if len(np.unique(valid_indices)) != len(valid_indices):
        raise ValueError("Validation split contains duplicate metadata indices")
    if set(train_indices) & set(valid_indices):
        raise ValueError("Training and validation metadata indices overlap")

    selected_indices = set(train_indices.tolist()) | set(valid_indices.tolist())
    metadata = pd.read_csv(
        cbm.METADATA_PATH,
        skiprows=lambda row_number: (
            row_number > 0 and row_number - 1 not in selected_indices
        ),
    )
    if len(metadata) != len(selected_indices):
        raise ValueError(
            f"Expected {len(selected_indices)} train/validation metadata rows, "
            f"found {len(metadata)}"
        )
    metadata["metadata_index"] = sorted(selected_indices)
    metadata = metadata.set_index("metadata_index", drop=False)

    required_columns = ["diagnosis_5class", "diagnosis_id"]
    for concept in cbm.CONCEPTS:
        required_columns.extend([f"{concept}_grouped", f"{concept}_id"])
    missing_columns = sorted(set(required_columns) - set(metadata.columns))
    if missing_columns:
        raise ValueError(
            "Verified metadata lacks required ground-truth labels or IDs: "
            f"{missing_columns}"
        )

    concept_class_names, concept_num_classes = cbm.derive_concept_mappings(metadata)
    derived_diagnosis_mapping = cbm.derive_diagnosis_mapping(metadata)
    if len(concept_class_names) != 7:
        raise ValueError("Verified metadata must define all seven project concepts")

    require_file(cbm.CONCEPT_MAPPING_PATH, "Verified concept class mapping")
    saved_concept_mapping = json.loads(
        cbm.CONCEPT_MAPPING_PATH.read_text(encoding="utf-8")
    )
    expected_concept_mapping = {
        concept: {
            str(class_id): class_name
            for class_id, class_name in enumerate(concept_class_names[concept])
        }
        for concept in cbm.CONCEPTS
    }
    if saved_concept_mapping != expected_concept_mapping:
        raise ValueError(
            "Ground-truth concept mappings do not match concept_class_mapping.json"
        )

    require_file(DIAGNOSIS_MAPPING_PATH, "Diagnosis class mapping")
    saved_diagnosis_mapping = json.loads(
        DIAGNOSIS_MAPPING_PATH.read_text(encoding="utf-8")
    )
    diagnosis_mapping = {
        int(class_id): str(class_name)
        for class_id, class_name in saved_diagnosis_mapping.items()
    }
    if diagnosis_mapping != derived_diagnosis_mapping:
        raise ValueError(
            "Diagnosis mapping does not match verified train/validation metadata"
        )

    for concept in cbm.CONCEPTS:
        grouped_column = f"{concept}_grouped"
        id_column = f"{concept}_id"
        metadata[id_column] = pd.to_numeric(
            metadata[id_column], errors="raise"
        ).astype(int)
        if metadata[grouped_column].isna().any():
            raise ValueError(f"Missing ground-truth labels in {grouped_column}")
        if not metadata[id_column].between(
            0, concept_num_classes[concept] - 1
        ).all():
            raise ValueError(f"Invalid concept IDs in {id_column}")
        expected_ids = metadata[grouped_column].map({
            class_name: class_id
            for class_id, class_name in enumerate(concept_class_names[concept])
        })
        if expected_ids.isna().any() or not np.array_equal(
            expected_ids.to_numpy(dtype=np.int64),
            metadata[id_column].to_numpy(dtype=np.int64),
        ):
            raise ValueError(
                f"Ground-truth labels and verified IDs disagree for {concept}"
            )

    metadata["diagnosis_id"] = pd.to_numeric(
        metadata["diagnosis_id"], errors="raise"
    ).astype(int)
    expected_diagnosis_ids = metadata["diagnosis_5class"].map({
        class_name: class_id
        for class_id, class_name in diagnosis_mapping.items()
    })
    if expected_diagnosis_ids.isna().any() or not np.array_equal(
        expected_diagnosis_ids.to_numpy(dtype=np.int64),
        metadata["diagnosis_id"].to_numpy(dtype=np.int64),
    ):
        raise ValueError(
            "Diagnosis labels and diagnosis IDs disagree in verified metadata"
        )

    train_frame = metadata.loc[train_indices].copy().reset_index(drop=True)
    valid_frame = metadata.loc[valid_indices].copy().reset_index(drop=True)
    if not np.array_equal(
        train_frame["metadata_index"].to_numpy(dtype=np.int64), train_indices
    ):
        raise AssertionError("Training metadata order differs from original split order")
    if not np.array_equal(
        valid_frame["metadata_index"].to_numpy(dtype=np.int64), valid_indices
    ):
        raise AssertionError("Validation metadata order differs from original split order")
    return (
        train_frame,
        valid_frame,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        train_indices,
        valid_indices,
    )


def build_oracle_features(frame, class_names, num_classes, split_name):
    blocks = []
    slices = {}
    offset = 0
    for concept in cbm.CONCEPTS:
        grouped_column = f"{concept}_grouped"
        id_column = f"{concept}_id"
        labels = frame[grouped_column]
        if labels.isna().any():
            raise ValueError(
                f"{split_name} ground-truth labels are missing for {concept}"
            )
        label_to_id = {
            label: class_id
            for class_id, label in enumerate(class_names[concept])
        }
        encoded_ids = labels.map(label_to_id)
        if encoded_ids.isna().any():
            unknown = sorted(set(labels) - set(label_to_id))
            raise ValueError(
                f"{split_name} contains unmapped {concept} labels: {unknown}"
            )
        encoded = encoded_ids.to_numpy(dtype=np.int64)
        metadata_ids = frame[id_column].to_numpy(dtype=np.int64)
        if not np.array_equal(encoded, metadata_ids):
            raise ValueError(
                f"{split_name} concept labels and IDs disagree for {concept}"
            )
        if (encoded < 0).any() or (encoded >= num_classes[concept]).any():
            raise ValueError(f"{split_name} has invalid encoded IDs for {concept}")

        block = np.eye(num_classes[concept], dtype=np.float32)[encoded]
        if not np.all(block.sum(axis=1) == 1.0):
            raise AssertionError(
                f"{split_name} one-hot block must sum exactly to one: {concept}"
            )
        blocks.append(block)
        slices[concept] = {
            "start": offset,
            "end": offset + num_classes[concept],
            "class_names": class_names[concept],
        }
        offset += num_classes[concept]

    features = np.concatenate(blocks, axis=1)
    if features.shape != (len(frame), 19):
        raise ValueError(
            f"{split_name} oracle features have shape {features.shape}; "
            f"expected {(len(frame), 19)}"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"{split_name} oracle features contain non-finite values")
    if offset != 19:
        raise AssertionError(f"Expected 19 concatenated concept features, found {offset}")
    for concept, bounds in slices.items():
        block = features[:, bounds["start"]:bounds["end"]]
        if not np.all(np.sum(block, axis=1) == 1.0):
            raise AssertionError(
                f"{split_name} oracle block does not sum exactly to one: {concept}"
            )
    return features, slices


def validation_metrics(head, features, labels, class_names):
    metrics = cbm.evaluate_head(head, features, labels, class_names)
    report = classification_report(
        labels,
        metrics["predictions"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    if not isinstance(report, dict):
        raise TypeError("Expected classification_report output_dict to be a dictionary")
    per_class = {}
    for class_name in class_names:
        class_report = report.get(class_name)
        if not isinstance(class_report, dict):
            raise ValueError(f"Missing per-class metrics for {class_name}")
        per_class[class_name] = {
            "precision": float(class_report["precision"]),
            "recall": float(class_report["recall"]),
            "f1-score": float(class_report["f1-score"]),
            "support": int(class_report["support"]),
        }
    melanoma_name = metrics["melanoma_class"]
    if melanoma_name not in per_class:
        raise ValueError("Verified diagnosis mapping has no Melanoma class")
    predictions = metrics["predictions"]
    head.eval()
    with torch.no_grad():
        logits = head(torch.from_numpy(features).to(cbm.DEVICE))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    if not np.array_equal(predictions, probabilities.argmax(axis=1)):
        raise AssertionError("Predicted classes do not match saved probabilities")
    result = {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class": per_class,
        "melanoma_class": melanoma_name,
        "melanoma_precision": per_class[melanoma_name]["precision"],
        "melanoma_recall": float(report[melanoma_name]["recall"]),
        "confusion_matrix": metrics["confusion_matrix"],
        "classification_report": report,
        "predictions": predictions,
        "probabilities": probabilities,
    }
    return result


def main():
    print(f"Device: {cbm.DEVICE}")
    (
        train_frame,
        valid_frame,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        train_indices,
        valid_indices,
    ) = read_train_validation_metadata()
    diagnosis_class_names = [
        diagnosis_mapping[class_id] for class_id in range(len(diagnosis_mapping))
    ]
    if len(diagnosis_class_names) != 5:
        raise ValueError("Expected five verified diagnosis classes")

    train_features, feature_slices = build_oracle_features(
        train_frame, concept_class_names, concept_num_classes, "training"
    )
    valid_features, validation_slices = build_oracle_features(
        valid_frame, concept_class_names, concept_num_classes, "validation"
    )
    if feature_slices != validation_slices:
        raise AssertionError("Training and validation oracle feature layouts differ")

    train_labels = train_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    valid_labels = valid_frame["diagnosis_id"].to_numpy(dtype=np.int64)
    if set(np.unique(train_labels)) != set(range(len(diagnosis_class_names))):
        raise ValueError("Training diagnosis labels do not cover the verified mapping")
    if not set(np.unique(valid_labels)).issubset(
        set(range(len(diagnosis_class_names)))
    ):
        raise ValueError("Validation diagnosis labels are outside the verified mapping")
    if train_features.shape != (413, 19) or valid_features.shape != (203, 19):
        raise AssertionError("Oracle feature arrays do not match original split sizes")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    concept_order_array = np.asarray(cbm.CONCEPTS, dtype=np.str_)
    class_mapping_json = json.dumps(concept_class_names, sort_keys=True)
    np.savez_compressed(
        OUTPUT_DIR / "oracle_train_features.npz",
        features=train_features,
        metadata_indices=train_indices,
        concepts=concept_order_array,
        concept_class_names_json=np.asarray(class_mapping_json),
    )
    np.savez_compressed(
        OUTPUT_DIR / "oracle_validation_features.npz",
        features=valid_features,
        metadata_indices=valid_indices,
        concepts=concept_order_array,
        concept_class_names_json=np.asarray(class_mapping_json),
    )

    train_counts, class_weights = cbm.class_weights_from_training(
        train_labels, len(diagnosis_class_names)
    )
    cbm.set_seed(cbm.SEED)
    head = cbm.DiagnosisHead(19, len(diagnosis_class_names)).to(cbm.DEVICE)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=cbm.DIAGNOSIS_LR,
        weight_decay=cbm.WEIGHT_DECAY,
    )
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_features),
            torch.from_numpy(train_labels),
        ),
        batch_size=cbm.DIAGNOSIS_BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(cbm.SEED),
        num_workers=0,
    )

    config = {
        "experiment": "Oracle Concept Benchmark for Diagnosis",
        "diagnostic_upper_bound_style_benchmark": True,
        "seed": cbm.SEED,
        "device": str(cbm.DEVICE),
        "training_split_size": len(train_frame),
        "validation_split_size": len(valid_frame),
        "test_data_loaded_or_used": False,
        "input_artifacts": {
            "verified_metadata": str(cbm.METADATA_PATH.relative_to(PROJECT_ROOT)),
            "concept_mapping": str(cbm.CONCEPT_MAPPING_PATH.relative_to(PROJECT_ROOT)),
            "diagnosis_mapping": str(DIAGNOSIS_MAPPING_PATH.relative_to(PROJECT_ROOT)),
            "training_split": str(cbm.SPLIT_FILES["train"]),
            "validation_split": str(cbm.SPLIT_FILES["valid"]),
        },
        "concept_order": cbm.CONCEPTS,
        "concept_class_names": concept_class_names,
        "concept_num_classes": concept_num_classes,
        "feature_dimension": 19,
        "feature_slices": feature_slices,
        "oracle_encoding": "one-hot ground-truth categorical concept labels",
        "diagnosis_class_order": diagnosis_class_names,
        "diagnosis_head": {
            "architecture": [19, 128, 5],
            "hidden_activation": "ReLU",
            "dropout": 0.3,
            "optimizer": "AdamW",
            "learning_rate": cbm.DIAGNOSIS_LR,
            "weight_decay": cbm.WEIGHT_DECAY,
            "batch_size": cbm.DIAGNOSIS_BATCH_SIZE,
            "maximum_epochs": cbm.DIAGNOSIS_MAX_EPOCHS,
            "early_stopping_patience": cbm.DIAGNOSIS_PATIENCE,
            "loss": "class-weighted cross-entropy",
            "class_weight_source": "original training diagnosis labels only",
            "training_class_counts": {
                diagnosis_class_names[class_id]: int(train_counts[class_id])
                for class_id in range(len(diagnosis_class_names))
            },
            "class_weights": class_weights.detach().cpu().tolist(),
            "initialization": "fresh DiagnosisHead after set_seed(42)",
        },
        "selection": {
            "metric": "validation macro-F1",
            "maximize": True,
            "strict_improvement_resets_patience": True,
            "validation_diagnosis_labels_used_only_for_evaluation_and_selection": True,
        },
        "historical_predicted_concept_references": HISTORICAL_RESULTS,
        "interpretation_warning": (
            "Oracle ground-truth concept inputs differ from imperfect predicted "
            "concept probabilities and cannot be presented as expected deployed "
            "CBM performance."
        ),
        "runtime_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "README.md").write_text(README, encoding="utf-8")

    history = []
    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = OUTPUT_DIR / "best_oracle_diagnosis_head.pth"
    for epoch in range(1, cbm.DIAGNOSIS_MAX_EPOCHS + 1):
        head.train()
        total_loss = 0.0
        total_examples = 0
        for features, labels in train_loader:
            features = features.to(cbm.DEVICE)
            labels = labels.to(cbm.DEVICE)
            if features.shape[1] != 19:
                raise ValueError("Diagnosis head received unexpected oracle feature dimension")
            if not torch.isfinite(features).all():
                raise ValueError("Diagnosis head received non-finite oracle features")
            optimizer.zero_grad(set_to_none=True)
            logits = head(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

        evaluated = validation_metrics(
            head, valid_features, valid_labels, diagnosis_class_names
        )
        epoch_loss = total_loss / total_examples
        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "validation_accuracy": evaluated["accuracy"],
            "validation_macro_f1": evaluated["macro_f1"],
            "validation_melanoma_precision": evaluated["melanoma_precision"],
            "validation_melanoma_recall": evaluated["melanoma_recall"],
        })
        pd.DataFrame(history).to_csv(
            OUTPUT_DIR / "oracle_training_history.csv", index=False
        )
        print(
            f"Diagnosis epoch {epoch}/{cbm.DIAGNOSIS_MAX_EPOCHS}: "
            f"train_loss={epoch_loss:.4f}, "
            f"validation_macro_f1={evaluated['macro_f1']:.4f}"
        )

        if evaluated["macro_f1"] > best_macro_f1:
            best_macro_f1 = evaluated["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in head.state_dict().items()
                },
                "input_dimension": 19,
                "output_dimension": len(diagnosis_class_names),
                "concept_order": cbm.CONCEPTS,
                "concept_class_names": concept_class_names,
                "concept_num_classes": concept_num_classes,
                "diagnosis_mapping": {
                    str(class_id): diagnosis_mapping[class_id]
                    for class_id in range(len(diagnosis_class_names))
                },
                "seed": cbm.SEED,
                "selection_metric": "validation macro-F1",
                "best_validation_macro_f1": best_macro_f1,
                "input_type": "ground-truth concept labels encoded as one-hot blocks",
            }, checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= cbm.DIAGNOSIS_PATIENCE:
            print(f"Early stopping; best oracle diagnosis-head epoch: {best_epoch}")
            break

    if best_epoch == 0:
        raise RuntimeError("No oracle diagnosis-head checkpoint was selected")
    selected_checkpoint = torch.load(
        checkpoint_path, map_location=cbm.DEVICE, weights_only=True
    )
    head.load_state_dict(selected_checkpoint["model_state_dict"], strict=True)
    final_metrics = validation_metrics(
        head, valid_features, valid_labels, diagnosis_class_names
    )

    report_without_predictions = {
        "accuracy": final_metrics["accuracy"],
        "macro_f1": final_metrics["macro_f1"],
        "per_class": final_metrics["per_class"],
        "melanoma_class": final_metrics["melanoma_class"],
        "melanoma_precision": final_metrics["melanoma_precision"],
        "melanoma_recall": final_metrics["melanoma_recall"],
        "confusion_matrix": final_metrics["confusion_matrix"],
        "diagnosis_class_order": diagnosis_class_names,
        "selected_epoch": best_epoch,
        "validation_case_count": len(valid_frame),
        "ground_truth_concept_inputs": True,
        "test_data_loaded_or_used": False,
        "limitation": (
            "Ground-truth concept inputs differ from deployed predicted concept "
            "probabilities; this is diagnostic and not deployable performance."
        ),
    }
    (OUTPUT_DIR / "oracle_validation_metrics.json").write_text(
        json.dumps(report_without_predictions, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "oracle_validation_classification_report.json").write_text(
        json.dumps(final_metrics["classification_report"], indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        final_metrics["confusion_matrix"],
        index=diagnosis_class_names,
        columns=diagnosis_class_names,
    ).to_csv(OUTPUT_DIR / "oracle_validation_confusion_matrix.csv")

    predictions = final_metrics["predictions"]
    probabilities = final_metrics["probabilities"]
    prediction_frame = pd.DataFrame({
        "metadata_index": valid_indices,
        "true_diagnosis_id": valid_labels,
        "true_diagnosis": [
            diagnosis_class_names[int(class_id)] for class_id in valid_labels
        ],
        "predicted_diagnosis_id": predictions,
        "predicted_diagnosis": [
            diagnosis_class_names[int(class_id)] for class_id in predictions
        ],
    })
    for class_id, class_name in enumerate(diagnosis_class_names):
        prediction_frame[f"probability_{class_name}"] = probabilities[:, class_id]
    prediction_frame.to_csv(
        OUTPUT_DIR / "oracle_validation_predictions.csv", index=False
    )

    comparison = {
        "interpretation": (
            "The oracle result is a diagnostic upper-bound-style benchmark only. "
            "Its ground-truth concept one-hot inputs differ from predicted concept "
            "probabilities, so it is not expected deployed CBM performance."
        ),
        "historical_predicted_concept_results": {
            name: {
                **values,
                "result_type": "fixed historical validation reference; not recomputed",
            }
            for name, values in HISTORICAL_RESULTS.items()
        },
        "oracle_concept_benchmark": {
            "result_type": "new ground-truth one-hot concept validation result",
            "selected_epoch": best_epoch,
            "accuracy": final_metrics["accuracy"],
            "macro_f1": final_metrics["macro_f1"],
            "melanoma_precision": final_metrics["melanoma_precision"],
            "melanoma_recall": final_metrics["melanoma_recall"],
            "per_class": final_metrics["per_class"],
            "confusion_matrix": final_metrics["confusion_matrix"],
            "diagnosis_class_order": diagnosis_class_names,
            "ground_truth_concept_labels_available_and_verified": True,
            "deployable_model": False,
        },
    }
    (OUTPUT_DIR / "oracle_diagnostic_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    print("\nOracle Concept Benchmark for Diagnosis")
    print("Ground-truth concept labels available and verified: Yes")
    print(f"Selected epoch: {best_epoch}")
    print(
        f"Validation accuracy={final_metrics['accuracy']:.6f}, "
        f"macro-F1={final_metrics['macro_f1']:.6f}, "
        f"Melanoma precision={final_metrics['melanoma_precision']:.6f}, "
        f"Melanoma recall={final_metrics['melanoma_recall']:.6f}"
    )
    print(
        "Limitation: oracle one-hot ground-truth concepts differ from predicted "
        "concept probabilities; these results are diagnostic and are not expected "
        "deployed CBM performance."
    )
    print("Test images and labels were not loaded or used.")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
