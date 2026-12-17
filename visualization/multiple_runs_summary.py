import pandas as pd
from _style import VIS_DIR, require

d = pd.read_csv(require(VIS_DIR / "multiple_runs_results.csv"))
assert len(d) == 10 and d["Seed"].is_unique, "expected 10 runs with distinct seeds"
f = d["Best Fitness"]
summary = pd.DataFrame([{
    "Runs": len(d),
    "Mean Fitness": f.mean(),
    "Std Fitness (sample, ddof=1)": f.std(ddof=1),
    "Best Fitness": f.max(),
    "Worst Fitness": f.min(),
    "Average Selected Features": d["Selected Features"].mean(),
}])
out = VIS_DIR / "multiple_runs_summary.csv"
summary.to_csv(out, index=False)
print(summary.T.to_string(header=False)); print("Saved", out)
