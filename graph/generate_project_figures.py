from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Historical baseline training curves
df = pd.read_csv(ROOT / "outputs" / "baseline" / "training_history.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(df["epoch"], df["train_loss"], label="Train", marker="o", ms=3)
axes[0].plot(df["epoch"], df["valid_loss"], label="Validation", marker="o", ms=3)
axes[0].set(title="Loss by Epoch", xlabel="Epoch", ylabel="Loss")
axes[0].legend()
axes[1].plot(df["epoch"], df["train_macro_f1"], label="Train", marker="o", ms=3)
axes[1].plot(df["epoch"], df["valid_macro_f1"], label="Validation", marker="o", ms=3)
axes[1].set(title="Macro-F1 by Epoch", xlabel="Epoch", ylabel="Macro-F1")
axes[1].legend()
save(fig, "01_baseline_training_curves.png")


# 2. Backbone validation comparison
backbones = pd.read_csv(ROOT / "outputs" / "backbone_comparison" / "comparison_summary.csv")
names = backbones["architecture"].str.replace("_", "-")
x = np.arange(len(names))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
b1 = axes[0].bar(x, backbones["best_valid_accuracy"], color="#4C78A8")
b2 = axes[1].bar(x, backbones["best_valid_macro_f1"], color="#F58518")
axes[0].set(title="Best Validation Accuracy", xticks=x, xticklabels=names, ylabel="Accuracy")
axes[1].set(title="Best Validation Macro-F1", xticks=x, xticklabels=names, ylabel="Macro-F1")
axes[0].set_ylim(0, 0.75)
axes[1].set_ylim(0, 0.65)
for ax, bars in [(axes[0], b1), (axes[1], b2)]:
    ax.tick_params(axis="x", rotation=25)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
save(fig, "02_backbone_validation_comparison.png")


# 3. HAM10000 class distribution
inventory = json.loads((ROOT / "outputs" / "ham10000_dataset_audit" / "dataset_inventory.json").read_text())
dist = inventory["class_distribution_images"]
labels = ["mel", "nv", "bcc", "akiec", "bkl", "vasc", "df"]
counts = [dist[x]["count"] for x in labels]
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(labels, counts, color=["#72B7B2", "#4C78A8", "#F58518", "#E45756", "#54A24B", "#B279A2", "#FF9DA6"])
ax.set(title="HAM10000 Image-Class Distribution", xlabel="Diagnosis", ylabel="Image Count")
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, f"{count:,}",
            ha="center", va="bottom", fontsize=9)
save(fig, "03_ham10000_class_distribution.png")


# 4. Five-fold CBM diagnosis training curves
df = pd.read_csv(ROOT / "outputs" / "cbm_diagnosis" / "training_history.csv")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].plot(df["epoch"], df["train_loss"], marker="o", ms=3)
axes[0].set(title="Training Loss", xlabel="Epoch", ylabel="Loss")
axes[1].plot(df["epoch"], df["valid_accuracy"], marker="o", ms=3, color="#4C78A8")
axes[1].set(title="Validation Accuracy", xlabel="Epoch", ylabel="Accuracy")
axes[2].plot(df["epoch"], df["valid_macro_f1"], marker="o", ms=3, color="#F58518")
axes[2].plot(df["epoch"], df["valid_melanoma_recall"], marker="o", ms=3, color="#E45756")
axes[2].set(title="Validation Metrics", xlabel="Epoch", ylabel="Score")
axes[2].legend(["Macro-F1", "Melanoma Recall"])
save(fig, "04_cbm_diagnosis_training_curves.png")


# 5. Concept predictor test performance
concept = json.loads((ROOT / "outputs" / "concept_predictor" / "test_metrics.json").read_text())
test = concept["test_metrics"]
names = [
    "Pigment\nNetwork", "Streaks", "Pigmentation", "Regression\nStructures",
    "Dots and\nGlobules", "Blue/Whitish\nVeil", "Vascular\nStructures",
]
accuracy = [test[f"{k}_accuracy"] for k in [
    "pigment_network", "streaks", "pigmentation", "regression_structures",
    "dots_and_globules", "blue_whitish_veil", "vascular_structures"]]
macro_f1 = [test[f"{k}_macro_f1"] for k in [
    "pigment_network", "streaks", "pigmentation", "regression_structures",
    "dots_and_globules", "blue_whitish_veil", "vascular_structures"]]
x = np.arange(len(names))
width = 0.38
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x-width/2, accuracy, width, label="Accuracy", color="#4C78A8")
ax.bar(x+width/2, macro_f1, width, label="Macro-F1", color="#F58518")
ax.set(title="Concept Predictor Test Performance", xlabel="Clinical Concept",
       ylabel="Score", xticks=x, xticklabels=names, ylim=(0, 1))
ax.legend()
save(fig, "05_concept_predictor_test_performance.png")


# 6. Validation model comparison
oof = json.loads((ROOT / "outputs" / "research_system_v1" /
                  "run_20261025T102137_137403Z_oof_ensemble_v2" /
                  "validation_report.json").read_text())
diagnosis = oof["diagnosis_validation_metrics"]
names = ["Image-only\nBaseline", "V1 CBM", "OOF Ensemble\nCBM"]
ensemble = diagnosis["cross_fitted_fold_ensemble_cbm_v2"]
accuracy = [
    diagnosis["image_only_resnet18_baseline"]["accuracy"],
    0.5714285714285714,
    ensemble["accuracy"],
]
macro_f1 = [
    diagnosis["image_only_resnet18_baseline"]["macro_f1"],
    0.4259,
    ensemble["macro_f1"],
]
x = np.arange(len(names))
width = 0.38
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x-width/2, accuracy, width, label="Accuracy", color="#4C78A8")
ax.bar(x+width/2, macro_f1, width, label="Macro-F1", color="#F58518")
ax.set(title="Validation Model Comparison", xlabel="Model", ylabel="Score",
       xticks=x, xticklabels=names, ylim=(0, 0.75))
ax.legend()
save(fig, "06_validation_model_comparison.png")


# 7. Final frozen CBM test confusion matrices
final_json = json.loads((ROOT / "outputs" / "final_cbm_evaluation" /
                         "run_20261118T125157_446480Z" /
                         "final_cbm_evaluation.json").read_text())
cm = np.array(final_json["test_diagnosis_summary"]["confusion_matrix"])
classes = final_json["test_diagnosis_summary"]["confusion_matrix_order"]
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm, cmap="Blues")
ax.set(title="Frozen CBM Test Confusion Matrix", xlabel="Predicted Label",
       ylabel="True Label", xticks=np.arange(len(classes)),
       yticks=np.arange(len(classes)), xticklabels=classes, yticklabels=classes)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black")
fig.colorbar(im, ax=ax, fraction=0.046)
save(fig, "07_final_cbm_test_confusion_matrix.png")


# 8. Final frozen CBM concept performance
summary = final_json["test_concept_summary"]["per_concept"]
names = [k.replace("_", "\n").title() for k in summary]
acc = [v["accuracy"] for v in summary.values()]
f1 = [v["macro_f1"] for v in summary.values()]
x = np.arange(len(names))
width = 0.38
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x-width/2, acc, width, label="Accuracy", color="#4C78A8")
ax.bar(x+width/2, f1, width, label="Macro-F1", color="#F58518")
ax.set(title="Frozen CBM Test Concept Performance", xlabel="Clinical Concept",
       ylabel="Score", xticks=x, xticklabels=names, ylim=(0, 1))
ax.legend()
save(fig, "08_final_cbm_concept_performance.png")


# 9. Synthetic concept corruption sensitivity
sensitivity = json.loads((ROOT / "outputs" / "concept_reliability_sensitivity" /
                          "sensitivity_summary.json").read_text())
rows = sensitivity["results_by_protocol_and_level"]
protocol_a = [r for r in rows if r["protocol"] == "A_matched_corruption"]
protocol_b = [r for r in rows if r["protocol"] == "B_clean_train_corrupted_inference"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, protocol, title in [
    (axes[0], protocol_a, "Matched Corruption"),
    (axes[1], protocol_b, "Clean-Train / Corrupted-Inference"),
]:
    levels = [r["corruption_level_percent"] for r in protocol]
    acc = [r["accuracy_mean"] for r in protocol]
    f1 = [r["macro_f1_mean"] for r in protocol]
    rec = [r["melanoma_recall_mean"] for r in protocol]
    ax.plot(levels, acc, marker="o", label="Accuracy")
    ax.plot(levels, f1, marker="o", label="Macro-F1")
    ax.plot(levels, rec, marker="o", label="Melanoma Recall")
    ax.set(title=title, xlabel="Synthetic Corruption (%)", ylabel="Score",
           ylim=(0, 1))
    ax.legend()
save(fig, "09_concept_corruption_sensitivity.png")


# 10. System architecture
fig, ax = plt.subplots(figsize=(13, 5))
ax.axis("off")
ax.set_xlim(0, 13)
ax.set_ylim(0, 5)
boxes = [
    (0.3, 1.5, 2.2, 2.0, "Dermoscopic\nImage", "#DDEBF7"),
    (3.2, 1.5, 2.2, 2.0, "Concept Bottleneck\n7 concepts / 19 values", "#E2F0D9"),
    (6.1, 1.5, 2.2, 2.0, "5-Class\nDiagnosis Head", "#FFF2CC"),
    (9.0, 2.8, 2.2, 1.1, "Independent\nAuditor", "#FCE4D6"),
    (9.0, 0.6, 2.2, 1.1, "Grad-CAM\nExplanation", "#E4DFEC"),
]
for x, y, w, h, text, color in boxes:
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color,
                               edgecolor="#44546A", linewidth=1.5))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=11)
for x1, x2, y in [(2.5, 3.2, 2.5), (5.4, 6.1, 2.5), (8.3, 9.0, 3.35), (8.3, 9.0, 1.15)]:
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#44546A"))
ax.text(6.5, 4.55, "CBM-Audit-Melanoma System Architecture",
        ha="center", va="center", fontsize=15, fontweight="bold")
save(fig, "10_system_architecture.png")


# 11. Derm7pt split sizes
split_sizes = {"Train": 413, "Validation": 203, "Historical Test": 395}
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(split_sizes.keys(), split_sizes.values(),
              color=["#4C78A8", "#F58518", "#B279A2"])
ax.set(title="Derm7pt Data Split Sizes", ylabel="Number of Cases")
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+8,
            str(bar.get_height()), ha="center", va="bottom", fontsize=10)
save(fig, "11_derm7pt_split_sizes.png")
