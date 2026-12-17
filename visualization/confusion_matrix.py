import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from _style import VIS_DIR, require, load_experiment, save

with open(require(VIS_DIR / "confusion_matrices.json")) as f:
    cms = json.load(f)["Decision Tree"]
exp = load_experiment(1)
labels = ["Benign", "Malignant"]
cols = [("Before GA", f"Before GA ({exp['n_features']} features)"),
        ("After GA", f"After GA ({exp['n_selected']} features)")]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (stage_key, stage_name) in zip(axes, cols):
    cm = np.array(cms[stage_key])
    acc = np.trace(cm) / cm.sum() * 100
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.grid(False)
    ax.set_title(f"{stage_name}\nAccuracy = {acc:.2f}%", fontsize=11)
fig.suptitle("Decision Tree Confusion Matrices on the Held-out Test Set (Experiment 1)",
             fontsize=14, fontweight="bold")
fig.tight_layout()
save(fig, "confusion_matrix.png")
plt.show()
