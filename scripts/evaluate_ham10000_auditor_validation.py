from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from independent_auditor.dataset import CLASS_NAMES, Ham10000Dataset, validate_manifest
from independent_auditor.inference import sha256_file
from independent_auditor.models import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "outputs" / "ham10000_dataset_audit" / "ham10000_split_manifest.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    frame, audit = validate_manifest(args.manifest, ("train", "validation"))
    dataset = Ham10000Dataset(frame, "validation", training=False)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("config", {})
    model = build_model(str(config.get("architecture", "efficientnet_b0")), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    labels, predictions, probabilities = [], [], []
    with torch.inference_mode():
        for inputs, targets, _ in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1)
            labels.append(targets.numpy())
            predictions.append(probs.argmax(dim=1).cpu().numpy())
            probabilities.append(probs.cpu().numpy())
    labels = np.concatenate(labels)
    predictions = np.concatenate(predictions)
    probabilities = np.concatenate(probabilities)
    cm = confusion_matrix(labels, predictions, labels=list(range(7)))
    report = classification_report(
        labels, predictions, labels=list(range(7)), target_names=list(CLASS_NAMES),
        zero_division=0, output_dict=True,
    )
    mel = CLASS_NAMES.index("mel")
    binary_true = labels == mel
    binary_pred = predictions == mel
    tp = int((binary_true & binary_pred).sum())
    fn = int((binary_true & ~binary_pred).sum())
    fp = int((~binary_true & binary_pred).sum())
    tn = int((~binary_true & ~binary_pred).sum())
    aucs = {}
    for index, name in enumerate(CLASS_NAMES):
        aucs[name] = float(roc_auc_score(labels == index, probabilities[:, index]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "partition": "validation",
        "test_partition_loaded": False,
        "sample_count": int(len(labels)),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "accuracy": float((labels == predictions).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "melanoma_sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "melanoma_specificity": tn / (tn + fp) if tn + fp else 0.0,
        "one_vs_rest_auc": aucs,
    }
    with (args.output_dir / "validation_metrics.json").open("w", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(7), CLASS_NAMES)
    ax.set_yticks(range(7), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(7):
        for j in range(7):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
