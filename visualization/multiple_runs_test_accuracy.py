import pandas as pd
import matplotlib.pyplot as plt
from _style import VIS_DIR, COLORS, require, save

d = pd.read_csv(require(VIS_DIR / "operator_runs.csv"))
d = d[(d["Family"] == "Selection") & (d["Operator"] == "Tournament")]
base = pd.read_csv(require(VIS_DIR / "accuracy_results.csv")).set_index("Model").loc["Decision Tree", "Before GA (%)"]
v = d["DT Test Acc (%)"]

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.boxplot(v, tick_labels=[f"After GA\n(avg {d['Selected Features'].mean():.1f} of 30 features)"],
           showmeans=True, patch_artist=True, widths=0.4,
           boxprops=dict(facecolor=COLORS["after"], alpha=0.45), medianprops=dict(color="black"))
ax.scatter([1] * len(v), v, color="black", s=16, alpha=0.5, zorder=3)
ax.axhline(base, color=COLORS["before"], ls="--", lw=2, label=f"Before GA - all 30 features ({base:.2f}%)")
ax.set_title(f"Decision Tree Test Accuracy over 10 GA Runs\nmean = {v.mean():.2f}%, std = {v.std(ddof=1):.2f}%")
ax.set_xlabel("Feature set")
ax.set_ylabel("Test Accuracy (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8)
fig.tight_layout()
save(fig, "multiple_runs_test_accuracy.png")
row = {"Model": "Decision Tree", "Before GA (30 features) %": base, "After GA mean %": round(v.mean(), 2),
       "After GA std %": round(v.std(ddof=1), 2), "After GA min %": round(v.min(), 2), "After GA max %": round(v.max(), 2),
       "Avg selected features": round(d["Selected Features"].mean(), 1),
       "Avg feature reduction %": round(d["Reduction (%)"].mean(), 1)}
pd.DataFrame([row]).to_csv(VIS_DIR / "multiple_runs_test_accuracy.csv", index=False)
print(pd.DataFrame([row]).T.to_string(header=False))
plt.show()
