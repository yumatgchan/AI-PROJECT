import pandas as pd
import matplotlib.pyplot as plt
from _style import VIS_DIR, COLORS, require, save

h = pd.read_csv(require(VIS_DIR / "fitness_history.csv"))
fig, ax = plt.subplots(figsize=(8, 5.2))
bp = ax.boxplot([h["Best Fitness"], h["Average Fitness"]],
                tick_labels=["Best Fitness", "Average Fitness"],
                patch_artist=True, showmeans=True, widths=0.5)
for patch, c in zip(bp["boxes"], [COLORS["best"], COLORS["avg"]]):
    patch.set_facecolor(c); patch.set_alpha(0.45)
for med in bp["medians"]:
    med.set_color("black")
ax.set_title("Fitness Distribution Across 30 Generations - Experiment 1")
ax.set_ylabel("Fitness")
fig.tight_layout()
save(fig, "fitness_boxplot.png")
plt.show()
