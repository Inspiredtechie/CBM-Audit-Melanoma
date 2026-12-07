
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import train_cbm_diagnosis as base


# Controlled treatment: change diagnosis loss only.
GAMMA = 2.0
OUTPUT_DIR = base.PROJECT_ROOT / "outputs" / "cbm_focal_loss"
SEED = base.SEED
DEVICE = base.DEVICE


class ClassWeightedFocalLoss(nn.Module):
    """Weighted focal loss; gamma=0 matches weighted CE normalization."""

    def __init__(self, class_weights, gamma=2.0):
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        self.register_buffer("class_weights", class_weights.detach().clone())
        self.gamma = float(gamma)

    def forward(self, logits, targets):
        log_probs = torch.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        sample_weights = self.class_weights[targets]
        losses = (
            -sample_weights
            * (1.0 - pt).clamp(min=0.0).pow(self.gamma)
            * log_pt
        )
        # Normalize as weighted cross-entropy does.
        return losses.sum() / sample_weights.sum().clamp_min(1e-12)


def main():
    base.set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (
        splits,
        concept_class_names,
        concept_num_classes,
        diagnosis_mapping,
        concept_checkpoint,
    ) = base.load_and_validate_project()

    diagnosis_names = [
        diagnosis_mapping[i] for i in range(len(diagnosis_mapping))
    ]
    n_classes = len(diagnosis_names)

    train_labels = splits["train"]["diagnosis_id"].to_numpy(dtype=np.int64)
    valid_labels = splits["valid"]["diagnosis_id"].to_numpy(dtype=np.int64)

    # Load and verify the saved OOF features against the current training split.
    oof_path = base.PROJECT_ROOT / "outputs" / "cbm_diagnosis" / (
        "oof_concept_probabilities.npz"
    )
    if not oof_path.is_file():
        raise FileNotFoundError(f"Missing OOF features: {oof_path}")

    with np.load(oof_path, allow_pickle=False) as saved:
        train_features = saved["features"].astype(np.float32)
        saved_indices = saved["metadata_indices"].astype(np.int64)
        saved_concepts = saved["concepts"].tolist()

    current_indices = splits["train"]["metadata_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(saved_indices, current_indices):
        raise ValueError("Saved OOF rows do not match the current training order")
    if saved_concepts != base.CONCEPTS:
        raise ValueError("Saved OOF concept order does not match")
    if train_features.shape[0] != len(train_labels):
        raise ValueError("OOF feature count and training labels differ")
    if not np.isfinite(train_features).all():
        raise ValueError("OOF features contain NaN/Inf")

    feature_dim = train_features.shape[1]

    # Recompute validation concept probabilities using the existing checkpoint.
    valid_dataset = base.Derm7ptConceptDataset(
        splits["valid"], base.eval_transform
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=base.BATCH_SIZE,
        shuffle=False,
        num_workers=base.NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )
    concept_model = base.SevenConceptResNet18(
        concept_num_classes, pretrained=False
    )
    concept_model.load_state_dict(
        concept_checkpoint["model_state_dict"], strict=True
    )
    concept_model = concept_model.to(DEVICE)
    valid_features = base.concept_probabilities(
        concept_model, valid_loader, concept_num_classes, feature_dim
    )
    del concept_model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    if valid_features.shape != (len(valid_labels), feature_dim):
        raise ValueError("Validation feature shape is incorrect")
    if not np.isfinite(valid_features).all():
        raise ValueError("Validation features contain NaN/Inf")

    train_counts, class_weights = base.class_weights_from_training(
        train_labels, n_classes
    )

    config_path = (
        base.PROJECT_ROOT / "outputs" / "cbm_diagnosis"
        / "experiment_config.json"
    )
    original_config = json.loads(config_path.read_text(encoding="utf-8"))

    config = {
        "experiment": "class_weighted_focal_loss_cbm",
        "control_config": str(config_path.relative_to(base.PROJECT_ROOT)),
        "loss": "class-weighted focal loss",
        "gamma": GAMMA,
        "class_weight_formula": "N / (K * class_count)",
        "class_weight_source": "training diagnosis labels only",
        "training_feature_source": str(
            oof_path.relative_to(base.PROJECT_ROOT)
        ),
        "training_feature_protocol": "reuse existing five-fold OOF features",
        "concept_checkpoint": original_config["selected_concept_checkpoint"],
        "concept_checkpoint_epoch": original_config[
            "selected_concept_checkpoint_epoch"
        ],
        "seed": SEED,
        "device": str(DEVICE),
        "diagnosis_head": original_config["diagnosis_head"],
        "split_sizes": {
            name: len(frame) for name, frame in splits.items()
        },
        "train_class_counts": {
            diagnosis_names[i]: int(train_counts[i])
            for i in range(n_classes)
        },
        "class_weights": {
            diagnosis_names[i]: float(class_weights[i].cpu())
            for i in range(n_classes)
        },
        "selection_metric": "validation macro-F1",
        "test_used_for_model_selection": False,
        "control_checkpoint": str(
            (base.PROJECT_ROOT / "outputs" / "cbm_diagnosis"
             / "best_cbm_diagnosis_head.pth").relative_to(
                 base.PROJECT_ROOT
             )
        ),
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    # Match the original diagnosis-head seed, architecture, optimizer,
    # learning rate, weight decay, batch size, and early stopping.
    base.set_seed(SEED)
    model = base.DiagnosisHead(feature_dim, n_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base.DIAGNOSIS_LR,
        weight_decay=base.WEIGHT_DECAY,
    )
    criterion = ClassWeightedFocalLoss(class_weights, gamma=GAMMA).to(DEVICE)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_features),
            torch.from_numpy(train_labels),
        ),
        batch_size=base.DIAGNOSIS_BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
    )

    best_f1 = -1.0
    best_epoch = 0
    patience_count = 0
    history = []
    checkpoint_path = OUTPUT_DIR / "best_cbm_focal_head.pth"

    for epoch in range(1, base.DIAGNOSIS_MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0

        for features, labels in train_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            count = len(labels)
            total_loss += float(loss.item()) * count
            total_examples += count

        validation = base.evaluate_head(
            model, valid_features, valid_labels, diagnosis_names
        )
        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_examples,
            "valid_accuracy": validation["accuracy"],
            "valid_macro_f1": validation["macro_f1"],
            "valid_melanoma_recall": validation["melanoma_recall"],
        }
        history.append(record)
        pd.DataFrame(history).to_csv(
            OUTPUT_DIR / "training_history.csv", index=False
        )

        print(
            f"Epoch {epoch}/{base.DIAGNOSIS_MAX_EPOCHS} | "
            f"loss={record['train_loss']:.4f} | "
            f"val_macro_f1={record['valid_macro_f1']:.4f} | "
            f"val_melanoma_recall={record['valid_melanoma_recall']:.4f}"
        )

        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            best_epoch = epoch
            patience_count = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "input_dimension": feature_dim,
                "output_dimension": n_classes,
                "concept_order": base.CONCEPTS,
                "concept_num_classes": concept_num_classes,
                "diagnosis_mapping": original_config["diagnosis_mapping"],
                "seed": SEED,
                "loss": "class_weighted_focal_loss",
                "gamma": GAMMA,
                "best_validation_macro_f1": best_f1,
            }, checkpoint_path)

            base.save_metrics(
                OUTPUT_DIR / "validation_metrics.json",
                validation,
                selected_epoch=epoch,
            )
        else:
            patience_count += 1

        if patience_count >= base.DIAGNOSIS_PATIENCE:
            print(f"Early stopping. Best epoch: {best_epoch}")
            break

    if best_epoch == 0:
        raise RuntimeError("No focal-loss checkpoint was selected")

    print("\nFocal-loss experiment completed.")
    print("Best epoch:", best_epoch)
    print("Best validation macro-F1:", round(best_f1, 6))
    print("Outputs:", OUTPUT_DIR)
    print("Test set was not loaded or evaluated.")


if __name__ == "__main__":
    main()
