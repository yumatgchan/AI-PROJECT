import pandas as pd
from _style import VIS_DIR, require, save

perf = pd.read_csv(require(VIS_DIR / "performance_metrics.csv"))
perf["Reduction (%)"] = ((1 - perf["Features"] / 30) * 100).round(1)
perf.insert(0, "Section", "A. Experiment 1 (seed 42) - test set")
perf.to_csv(VIS_DIR / "final_results_table_A_before_after.csv", index=False)

op = pd.read_csv(require(VIS_DIR / "operator_summary.csv"))
tbl = pd.DataFrame({
    "Comparison": op["Family"], "Operator": op["Operator"] + op["Is baseline"].map({True: " (baseline)", False: ""}),
    "Runs": op["Runs"],
    "Best Fitness": op["Best Fitness (mean)"].map("{:.4f}".format) + " ± " + op["Best Fitness (std)"].map("{:.4f}".format),
    "Selected Features": op["Selected Features (mean)"].map("{:.1f}".format) + " ± " + op["Selected Features (std)"].map("{:.1f}".format),
    "Reduction (%)": op["Reduction (%) (mean)"].map("{:.1f}".format),
    "DT Test Acc (%)": op["DT Test Acc (%) (mean)"].map("{:.2f}".format) + " ± " + op["DT Test Acc (%) (std)"].map("{:.2f}".format),
    "DT Test Recall (%)": op["DT Test Recall (%) (mean)"].map("{:.2f}".format) + " ± " + op["DT Test Recall (%) (std)"].map("{:.2f}".format),
})
tbl.to_csv(VIS_DIR / "final_results_table_B_operators.csv", index=False)
print(perf.to_string(index=False)); print(); print(tbl.to_string(index=False))
