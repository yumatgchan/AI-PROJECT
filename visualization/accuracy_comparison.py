import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from _style import VIS_DIR, COLORS, require, load_experiment, save

df = pd.read_csv(require(VIS_DIR / "performance_metrics.csv"))
df = df[df["Model"] == "Decision Tree"].set_index("Stage")
exp = load_experiment(1)
n_sel, n_all = exp["n_selected"], exp["n_features"]

metrics = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)"]
before, after = df.loc["Before GA", metrics].to_numpy(float), df.loc["After GA", metrics].to_numpy(float)
x = np.arange(len(metrics)); w = 0.36

fig, ax = plt.subplots(figsize=(9, 5.5))
b1 = ax.bar(x - w/2, before, w, color=COLORS["before"], label=f"Before GA ({n_all} features)")
b2 = ax.bar(x + w/2, after, w, color=COLORS["after"], label=f"After GA ({n_sel} features)")
ax.bar_label(b1, fmt="%.2f%%", padding=3, fontsize=9)
ax.bar_label(b2, fmt="%.2f%%", padding=3, fontsize=9)
ax.set_xticks(x, [m.replace(" (%)", "") for m in metrics])
ax.set_xlabel("Metric (Decision Tree, malignant = positive class)")
ax.set_ylabel("Test Score (%)")
ax.set_title("Decision Tree Performance Before and After GA Feature Selection (Experiment 1)")
ax.set_ylim(70, 100)
ax.legend(loc="upper right")
fig.text(0.01, -0.01, "Held-out test set (20%, stratified, random_state=42, 114 samples). Y-axis starts at 70%.",
         fontsize=8, color=COLORS["neutral"])
fig.tight_layout()
save(fig, "accuracy_comparison.png")
plt.show()
