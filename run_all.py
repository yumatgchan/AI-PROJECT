import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
env = dict(os.environ, MPLBACKEND="Agg")


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


for nb in ("geneticAlgorithm.ipynb", "Performance_Evaluation.ipynb"):
    run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
         "--ExecutePreprocessor.timeout=3600", nb])

for script in ("ga_convergence", "fitness_boxplot", "feature_reduction", "selection_comparison",
               "crossover_comparison", "mutation_comparison", "convergence_comparison", "parameter_comparison",
               "execution_time", "train_vs_test_accuracy", "flowcharts",
               "multiple_runs_summary",
               "multiple_runs_boxplot", "feature_frequency", "accuracy_comparison", "confusion_matrix",
               "multiple_runs_test_accuracy", "final_results_table"):
    run([sys.executable, f"visualization/{script}.py"])
run([sys.executable, "decision_tree_baseline.py"])
print("\nAll results and figures regenerated.")
