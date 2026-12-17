import pandas as pd
from _style import VIS_DIR, require, parameter_boxplot

for family in dict.fromkeys(pd.read_csv(require(VIS_DIR / "parameter_runs.csv"))["Family"]):
    parameter_boxplot(family)
