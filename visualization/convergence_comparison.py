import pandas as pd
from _style import VIS_DIR, require, convergence_plot

for family in dict.fromkeys(pd.read_csv(require(VIS_DIR / "setting_convergence.csv"))["Family"]):
    convergence_plot(family)
