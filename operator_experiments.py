import json
import time
import numpy as np
import pandas as pd
import ga_core
from ga_core import ROOT

VIS = ROOT / "visualization"
SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 123]
BASELINE = dict(selection="tournament", crossover="onePoint", mutation="bitflip")
DISPLAY = {"roulette": "Roulette", "tournament": "Tournament", "rank": "Rank",
           "onePoint": "One-Point", "twoPoint": "Two-Point", "uniform": "Uniform",
           "bitflip": "Bit-Flip", "random": "Random"}
FAMILIES = {"Selection": ("selection", list(ga_core.SELECTIONS)),
            "Crossover": ("crossover", list(ga_core.CROSSOVERS)),
            "Mutation": ("mutation", list(ga_core.MUTATIONS))}


def summarise(runs_df):
    metrics = ["Best Fitness", "Selected Features", "Reduction (%)", "DT Test Acc (%)", "DT Test Recall (%)"]
    g = runs_df.groupby(["Family", "Operator"], sort=False)[metrics]
    summ = g.mean().round(4).add_suffix(" (mean)").join(g.std(ddof=1).round(4).add_suffix(" (std)"))
    summ.insert(0, "Runs", g.size())
    summ = summ.reset_index()
    summ["Is baseline"] = [DISPLAY[BASELINE[FAMILIES[f][0]]] == o for f, o in zip(summ["Family"], summ["Operator"])]
    return summ


def main():
    problem = ga_core.FeatureSelectionProblem()
    n = problem.n_features
    ckpt = VIS / ".operator_checkpoint.json"
    saved = json.load(open(ckpt)) if ckpt.exists() else {}
    cache, rows = {tuple(k.split("|")): v for k, v in saved.items()}, []
    t0 = time.time()
    
    
    for family, (slot, names) in FAMILIES.items():
        for name in names:
            cfg = dict(BASELINE, **{slot: name})
            key = (cfg["selection"], cfg["crossover"], cfg["mutation"])
            if key not in cache:
                runs = []
                
                
                for seed in SEEDS:
                    best, fit, _ = ga_core.run_ga(problem, seed=seed, **cfg)
                    test = problem.evaluate_on_test(best)
                    runs.append({"Seed": seed, "Best Fitness": fit, "Selected Features": int(best.sum()),
                                 "Reduction (%)": 100 * (1 - best.sum() / n),"DT Test Acc (%)": 100 * test["Decision Tree"]["accuracy"],
                                 "DT Test Recall (%)": 100 * test["Decision Tree"]["recall"],"Chromosome": "".join(str(int(v)) for v in best)})
                    
                cache[key] = runs
                json.dump({"|".join(k): v for k, v in cache.items()}, open(ckpt, "w"))
                print(f"[{time.time() - t0:5.0f}s] {family:<9} {DISPLAY[name]:<10} "
                      f"mean fitness {np.mean([r['Best Fitness'] for r in runs]):.4f}", flush=True)
            for r in cache[key]:
                rows.append({"Family": family, "Operator": DISPLAY[name], **cfg, **r})

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(VIS / "operator_runs.csv", index=False)

    summ = summarise(runs_df)
    summ.to_csv(VIS / "operator_summary.csv", index=False)
    print(summ[["Family", "Operator", "Best Fitness (mean)", "Best Fitness (std)", "Selected Features (mean)","DT Test Acc (%) (mean)"]].to_string(index=False))
    ckpt.unlink(missing_ok=True)
    print(f"\nDone in {time.time() - t0:.0f}s. Saved operator_runs.csv and operator_summary.csv")


if __name__ == "__main__":
    main()
