from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "breast_cancer_wisconsin_clean.csv"
DT_PARAMS = dict(criterion="gini", random_state=42)


def build_model(name="tree"):
    if name == "tree":
        return DecisionTreeClassifier(**DT_PARAMS)
    raise ValueError(f"Unknown classifier '{name}' (the project uses a Decision Tree only)")


def roulette_selection(rng, pop, scores):
    probs = scores / scores.sum()
    return pop[rng.choice(len(pop), p=probs)].copy()

def tournament_selection(rng, pop, scores, k=3):
    index = rng.choice(len(pop), size=k, replace=False)
    return pop[index[np.argmax(scores[index])]].copy()

def rank_selection(rng, pop, scores):
    ranks = np.empty(len(scores), dtype=float)
    ranks[np.argsort(scores)] = np.arange(1, len(scores) + 1)
    probs = ranks / ranks.sum()
    return pop[rng.choice(len(pop), p=probs)].copy()

def one_point(rng, p1, p2):
    pt = rng.integers(1, len(p1))
    return (np.concatenate((p1[:pt], p2[pt:])), np.concatenate((p2[:pt], p1[pt:])))

def two_point(rng, p1, p2):
    pt1, pt2 = sorted(rng.choice(np.arange(1, len(p1)), size=2, replace=False))
    c1, c2 = p1.copy(), p2.copy()
    c1[pt1:pt2], c2[pt1:pt2] = p2[pt1:pt2].copy(), p1[pt1:pt2].copy()
    return c1, c2

def uniform(rng, p1, p2, swap_prob=0.5):
    swap = rng.random(len(p1)) < swap_prob
    return np.where(swap, p2, p1), np.where(swap, p1, p2)

def _repair(rng, c):
    if c.sum() == 0:
        c[rng.integers(len(c))] = 1
    return c

def bit_flip(rng, c, rate):
    c = c.copy()
    flip = rng.random(len(c)) < rate
    c[flip] = 1 - c[flip]
    return _repair(rng, c)

def random_mutation(rng, c, rate):
    c = c.copy()
    chosen = rng.random(len(c)) < rate
    c[chosen] = rng.integers(0, 2, size=chosen.sum())
    return _repair(rng, c)

def generational(pop, scores, breed, elitism, evaluate):
    order = np.argsort(scores)[::-1]
    elites = [pop[j].copy() for j in order[:elitism]]
    return np.array(elites + breed(len(pop) - len(elites)))

def steady_state(pop, scores, breed, elitism, evaluate, rate=0.2):
    n_replace = max(1, int(round(rate * len(pop))))
    new_pop = pop.copy()
    new_pop[np.argsort(scores)[:n_replace]] = np.array(breed(n_replace))
    return new_pop

def mu_plus_lambda(pop, scores, breed, elitism, evaluate):
    offspring = np.array(breed(len(pop)))
    combined = np.vstack([pop, offspring])
    combined_scores = np.concatenate([scores, evaluate(offspring)])
    order = np.argsort(combined_scores)[::-1]
    return combined[order[:len(pop)]].copy()



SELECTIONS = {"roulette": roulette_selection, "tournament": tournament_selection, "rank": rank_selection}
CROSSOVERS = {"onePoint": one_point, "twoPoint": two_point, "uniform": uniform}
MUTATIONS = {"bitflip": bit_flip, "random": random_mutation}
SURVIVORS = {"generational": generational, "steadyState": steady_state, "muPlusLambda": mu_plus_lambda}
SEED_SPLIT = 42


class FeatureSelectionProblem:

    def __init__(self, csv_path=DATA_FILE, classifier="tree", alpha=0.01):
        df = pd.read_csv(csv_path)
        X_df = df.drop(columns=["diagnosis"])
        self.y = (df["diagnosis"] == "M").astype(int).values
        self.feature_names = X_df.columns.to_numpy()
        self.X = X_df.values
        self.n_features = self.X.shape[1]
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=SEED_SPLIT)
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED_SPLIT)
        self.classifier, self.alpha = classifier, alpha
        self.model = build_model(classifier)
        self._cache = {}


    def fitness(self, chromosome):
        chromosome = np.asarray(chromosome)
        key = chromosome.tobytes()
        if key in self._cache:
            return self._cache[key]
        if chromosome.sum() == 0:
            return 0.0
        mask = chromosome.astype(bool)
        acc = cross_val_score(self.model, self.X_train[:, mask], self.y_train,cv=self.cv, scoring="accuracy").mean()
        score = acc - self.alpha * (chromosome.sum() / self.n_features)
        self._cache[key] = score
        return score

    def baseline_cv_accuracy(self):
        return cross_val_score(self.model, self.X_train, self.y_train, cv=self.cv, scoring="accuracy").mean()

    def evaluate_on_test(self, chromosome):
        mask = np.asarray(chromosome).astype(bool)
        clf = build_model("tree").fit(self.X_train[:, mask], self.y_train)
        p = clf.predict(self.X_test[:, mask])
        return {"Decision Tree": dict(accuracy=accuracy_score(self.y_test, p), precision=precision_score(self.y_test, p),
                                      recall=recall_score(self.y_test, p), f1=f1_score(self.y_test, p), confusion=confusion_matrix(self.y_test, p).tolist())}


def run_ga(problem, selection="tournament", crossover="onePoint", mutation="bitflip", seed=42,pop_size=30, generations=30, crossover_rate=0.8, mutation_rate=0.02, elitism=2,
           callback=None, should_stop=None, survivor="generational"):
    
    
    rng = np.random.default_rng(seed)
    
    
    sel, cro, mut = SELECTIONS[selection], CROSSOVERS[crossover], MUTATIONS[mutation]
    surv = SURVIVORS[survivor]
    n = problem.n_features

    pop = rng.integers(0, 2, size=(pop_size, n))
    for ind in pop:
        if ind.sum() == 0:
            ind[rng.integers(n)] = 1

    history, best_ind, best_score = [], None, -1

    def evaluate(p):
        return np.array([problem.fitness(ind) for ind in p])

    def breed(n_children):
        children = []
        while len(children) < n_children:
            p1, p2 = sel(rng, pop, scores), sel(rng, pop, scores)
            if rng.random() < crossover_rate:
                c1, c2 = cro(rng, p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()
            children.append(mut(rng, c1, mutation_rate))
            if len(children) < n_children:
                children.append(mut(rng, c2, mutation_rate))
        return children

    for gen in range(generations):
        if should_stop is not None and should_stop():
            break
        scores = evaluate(pop)
        i = int(np.argmax(scores))
        gen_best_ind, gen_best_score = pop[i].copy(), scores[i]
        if gen_best_score > best_score:
            best_ind, best_score = gen_best_ind, gen_best_score
        rec = {"generation": gen, "best_fitness": float(scores.max()), "avg_fitness": float(scores.mean()),
               "n_features": int(gen_best_ind.sum())}
        history.append(rec)
        if callback:
            callback(rec)

        pop = surv(pop, scores, breed, elitism, evaluate)


    return best_ind, float(best_score), pd.DataFrame(history)
