import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from _style import VIS_DIR, COLORS, require, save, load_experiment

names = load_experiment(1)["selected_features"]
cols = pd.read_csv(require(VIS_DIR.parent / "breast_cancer_wisconsin_clean.csv"), nrows=1).drop(columns="diagnosis").columns
d = pd.read_csv(require(VIS_DIR / "multiple_runs_results.csv"), dtype={"Chromosome": str})
M = np.array([[int(c) for c in s] for s in d["Chromosome"].astype(str)])
freq = M.sum(axis=0)
order = np.argsort(freq)[::-1]

fig, ax = plt.subplots(figsize=(9, 8))
bars = ax.barh([cols[i] for i in order][::-1], freq[order][::-1], color=COLORS["before"])
ax.bar_label(bars, padding=3, fontsize=8)
ax.set_xlim(0, len(M) + 1)
ax.set_xlabel(f"Times selected (out of {len(M)} independent GA runs)")
ax.set_ylabel("Feature")
ax.set_title("Feature Selection Frequency Across 10 GA Runs")
fig.tight_layout()
save(fig, "feature_frequency.png")
pd.DataFrame({"Feature": cols[order], "Times selected": freq[order],
              "Frequency (%)": (100 * freq[order] / len(M)).round(1)}).to_csv(VIS_DIR / "feature_frequency.csv", index=False)
plt.show()
