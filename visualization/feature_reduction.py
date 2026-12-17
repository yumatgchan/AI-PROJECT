import matplotlib.pyplot as plt
from _style import COLORS, load_experiment, save

exp = load_experiment(1)
orig, sel = exp["n_features"], exp["n_selected"]
reduction = (orig - sel) / orig * 100

fig, ax = plt.subplots(figsize=(7.5, 5.2))
bars = ax.bar(["Original Features", "Selected Features"], [orig, sel],
              color=[COLORS["before"], COLORS["after"]], width=0.55)
ax.bar_label(bars, fmt="%d", padding=3, fontsize=11)
ax.set_ylabel("Number of Features")
ax.set_xlabel("Feature Set")
ax.set_title("Feature Reduction using Genetic Algorithm (Experiment 1)")
ax.set_ylim(0, orig * 1.18)
ax.text(0.5, 0.5, f"Feature reduction: {reduction:.1f}%\n({orig} -> {sel} features)",
        transform=ax.transAxes, ha="center", fontsize=12,
        bbox=dict(boxstyle="round", fc="white", ec=COLORS["neutral"]))
fig.tight_layout()
save(fig, "feature_reduction.png")
plt.show()
