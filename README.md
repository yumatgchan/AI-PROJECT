# Feature Selection Using a Genetic Algorithm to Train Decision Trees

Dataset: Breast Cancer Wisconsin (Diagnostic), 569 samples, 30 features.
Fitness = 5-fold CV accuracy of a Decision Tree on the training split - 0.01 x (selected / total features).
The test split is used only once, after the GA finishes.

## Files
- `geneticAlgorithm.ipynb`: GA implementation and experiments.
- `Performance_Evaluation.ipynb`: Decision Tree metrics before and after feature selection.
- `operator_experiments.py`: selection / crossover / mutation comparison over 10 seeds.
- `ga_core.py`: GA engine used by the GUI and the operator experiments.
- `decision_tree_baseline.py`: Decision Tree on all features and on the selected features, with tree plots.
- `gui_app.py`: simple desktop app to run the GA.
- `visualization/`: chart scripts, CSV / JSON results and figures.
- `run_all.py`: runs everything.

## How to run
1. `pip install -r requirements.txt`
2. Run `geneticAlgorithm.ipynb`, then `Performance_Evaluation.ipynb`.
3. Run the scripts in `visualization/` (or `python run_all.py`, about 8-10 minutes).
4. `python gui_app.py` for the GUI.

## Main results
- Experiment 1 (tournament / one-point / bit-flip, seed 42): 12 of 30 features (60% reduction), Decision Tree test accuracy 92.98% -> 91.23%.
- 10 independent runs: mean fitness 0.9600 (std 0.0040), 13.3 features on average (55.7% reduction), Decision Tree test accuracy 92.46% (std 1.38).
- Operator comparison (mean best fitness over 10 seeds): Roulette 0.9577, Tournament 0.9600, Rank 0.9628; One-Point 0.9600, Two-Point 0.9634, Uniform 0.9642; Bit-Flip 0.9600, Random 0.9587.
