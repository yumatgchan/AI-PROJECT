import pandas as pd
import matplotlib.pyplot as plt
from _style import VIS_DIR, COLORS, require, save

d = pd.read_csv(require(VIS_DIR / "multiple_runs_results.csv"))
s = pd.read_csv(require(VIS_DIR / "multiple_runs_summary.csv")).iloc[0]
f = d["Best Fitness"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1, 1.6]})
bp = a1.boxplot(f, tick_labels=["10 Independent GA Runs"], showmeans=True, patch_artist=True, widths=0.45)
bp["boxes"][0].set_facecolor(COLORS["before"]); bp["boxes"][0].set_alpha(0.35)
bp["medians"][0].set_color("black")
jit = (pd.Series(range(len(f))) - (len(f) - 1) / 2) * 0.02
a1.scatter(1 + jit, f, color=COLORS["after"], edgecolor="black", zorder=3, label="Individual runs")
a1.plot([], [], "^", color="green", label="Mean"); a1.plot([], [], color="black", label="Median")
a1.set_ylabel("Best Fitness"); a1.set_xlabel("GA Runs")
a1.set_title("Distribution of Best Fitness")
a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=9)
a1.text(0.03, 0.97, f"Mean = {s['Mean Fitness']:.4f}\nStd = {s['Std Fitness (sample, ddof=1)']:.4f}\n"
        f"Best = {s['Best Fitness']:.4f}\nWorst = {s['Worst Fitness']:.4f}",
        transform=a1.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec=COLORS["neutral"]))

bars = a2.bar(d["Seed"].astype(str), f, color=COLORS["before"], width=0.65)
a2.axhline(s["Mean Fitness"], color=COLORS["accent"], ls="--", label="Mean fitness")
for b, n in zip(bars, d["Selected Features"]):
    a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0004, f"{n}f", ha="center", fontsize=8)
a2.set_ylim(f.min() - 0.01, f.max() + 0.006)
a2.set_xlabel("Random seed"); a2.set_ylabel("Best Fitness")
a2.set_title("Best Fitness per Seed (label = # selected features)")
a2.legend(loc="lower right")
fig.suptitle("Best Fitness Across 10 Independent GA Runs (tournament / one-point / bit-flip)",
             fontsize=14, fontweight="bold")
fig.tight_layout()
save(fig, "multiple_runs_boxplot.png")
plt.show()
