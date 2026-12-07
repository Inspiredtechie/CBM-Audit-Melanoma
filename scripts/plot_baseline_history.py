
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parent.parent
history_path = (
    project_root / "outputs" / "baseline" / "training_history.csv"
)

df = pd.read_csv(history_path)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(df["epoch"], df["train_loss"], label="Train")
axes[0].plot(df["epoch"], df["valid_loss"], label="Validation")
axes[0].set_title("Loss by Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    df["epoch"], df["train_macro_f1"], label="Train macro-F1"
)
axes[1].plot(
    df["epoch"], df["valid_macro_f1"], label="Validation macro-F1"
)
axes[1].set_title("Macro-F1 by Epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Macro-F1")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()
