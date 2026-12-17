import json
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from _style import VIS_DIR, COLORS, save

FILL = {"io": "#E8F1FA", "step": "#EEF6EE", "op": "#FFF3E6", "end": "#F2F2F2", "decision": "#FDECEC"}
EDGE = {"io": COLORS["before"], "step": COLORS["best"], "op": COLORS["after"], "end": COLORS["neutral"],
        "decision": COLORS["accent"]}


def box(ax, x, y, w, h, text, kind="step", size=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, wrap=True)


def diamond(ax, x, y, w, h, text):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                         fc=FILL["decision"], ec=EDGE["decision"], lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=10)


def arrow(ax, x1, y1, x2, y2, label=None, label_xy=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.4, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*(label_xy or ((x1 + x2) / 2, (y1 + y2) / 2)), label, fontsize=9, fontweight="bold",
                color=COLORS["accent"], ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1))


def line(ax, xs, ys):
    ax.plot(xs, ys, color="#333333", lw=1.4, solid_capstyle="butt")


def ga_flowchart():
    fig, ax = plt.subplots(figsize=(11.5, 11))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(3.2, 14)
    ax.axis("off")
    mx, rx, w, rw, h = 3.0, 8.4, 4.4, 4.4, 0.8

    box(ax, mx, 13.3, 2.4, 0.6, "Start", "end")
    box(ax, mx, 12.3, w, h, "Load Breast Cancer Wisconsin data\n569 samples, 30 features\nStratified split: 80% train / 20% test", "io", 9)
    box(ax, mx, 11.1, w, h, "Initialise population (size N)\nrandom binary chromosomes of 30 genes\nrepair: all-zero -> set one gene to 1")
    box(ax, mx, 9.3, w, h + 0.1, "Evaluate fitness of every chromosome\nDecision Tree, 5-fold CV on training data\nfitness = CV accuracy - alpha x k / 30")
    box(ax, mx, 8.1, w, h - 0.1, "Record best and average fitness\nkeep the best chromosome found so far")
    diamond(ax, mx, 6.8, 3.4, 1.2, "Generation <\nmax generations?")
    box(ax, mx, 5.4, w, h - 0.1, "Return the best chromosome\n(selected feature subset)")
    box(ax, mx, 4.3, w, h, "Train Decision Tree on selected features\nevaluate once on the test set\naccuracy, precision, recall, F1, reduction %", "io", 9)

    box(ax, rx, 6.8, rw, h, "Parent selection\nRoulette  |  Tournament (k = 3)  |  Rank", "op")
    box(ax, rx, 7.95, rw, h, "Crossover with rate pc\nOne-Point  |  Two-Point  |  Uniform", "op")
    box(ax, rx, 9.1, rw, h, "Mutation with rate pm\nBit-Flip  |  Random  (+ repair)", "op")
    box(ax, rx, 10.25, rw, h, "Survivor selection\nGenerational + elitism  |  Steady-State  |  Mu + Lambda", "op", 9)

    arrow(ax, mx, 13.0, mx, 12.3 + h / 2)
    arrow(ax, mx, 12.3 - h / 2, mx, 11.1 + h / 2)
    arrow(ax, mx, 11.1 - h / 2, mx, 9.3 + (h + 0.1) / 2)
    arrow(ax, mx, 9.3 - (h + 0.1) / 2, mx, 8.1 + (h - 0.1) / 2)
    arrow(ax, mx, 8.1 - (h - 0.1) / 2, mx, 6.8 + 0.6)
    arrow(ax, mx, 6.8 - 0.6, mx, 5.4 + (h - 0.1) / 2, "No", (mx + 0.35, 6.0))
    arrow(ax, mx, 5.4 - (h - 0.1) / 2, mx, 4.3 + h / 2)
    arrow(ax, mx + 1.7, 6.8, rx - rw / 2, 6.8, "Yes", (mx + 2.4, 7.05))
    arrow(ax, rx, 6.8 + h / 2, rx, 7.95 - h / 2)
    arrow(ax, rx, 7.95 + h / 2, rx, 9.1 - h / 2)
    arrow(ax, rx, 9.1 + h / 2, rx, 10.25 - h / 2)
    line(ax, [rx - rw / 2, mx + 0.9], [10.25, 10.25])
    arrow(ax, mx + 0.9, 10.25, mx + 0.9, 9.3 + (h + 0.1) / 2)
    ax.text((rx - rw / 2 + mx + 0.9) / 2 + 0.3, 10.4, "next generation", fontsize=9, color=COLORS["neutral"], ha="center")
    ax.set_title("Genetic Algorithm for Feature Selection - Flowchart", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "flowchart_ga.png")
    plt.show()


def encoding_fitness_diagram():
    try:
        chrom = json.load(open(VIS_DIR / "experiment_1_best.json"))["best_chromosome"]
    except Exception:
        chrom = [0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0]
    fig, ax = plt.subplots(figsize=(14, 6.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    ax.text(7, 6.0, "Chromosome = 30 binary genes, one per feature  (example: best chromosome of Experiment 1)",
            ha="center", fontsize=11, fontweight="bold")
    cw, x0, y0 = 0.42, 0.7, 4.9
    for i, g in enumerate(chrom):
        ax.add_patch(FancyBboxPatch((x0 + i * cw, y0), cw * 0.9, 0.55, boxstyle="square,pad=0",
                                    fc=COLORS["best"] if g else "white", ec="#333333", lw=1))
        ax.text(x0 + i * cw + cw * 0.45, y0 + 0.27, str(g), ha="center", va="center", fontsize=10,
                color="white" if g else "#333333", fontweight="bold")
        ax.text(x0 + i * cw + cw * 0.45, y0 - 0.22, str(i + 1), ha="center", va="center", fontsize=7,
                color=COLORS["neutral"])
    ax.text(x0, y0 - 0.55, "gene i = 1 -> feature i is used;  gene i = 0 -> feature i is dropped.   "
            f"Here k = {sum(chrom)} of 30 features are selected.", fontsize=9, color=COLORS["neutral"])

    steps = [("Feature mask\nX_train[:, gene == 1]\n(455 x k)", "io"),
             ("Decision Tree\n(gini, random_state = 42)\n5-fold stratified CV\non training data only", "step"),
             ("CV accuracy\nmean of the 5 folds", "step"),
             ("Fitness\n= CV accuracy - alpha x k / 30\n(alpha = 0.01)", "op")]
    xs = [1.9, 5.3, 8.6, 11.9]
    for (t, kind), x in zip(steps, xs):
        box(ax, x, 2.4, 2.8, 1.5, t, kind, 10)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + 1.4, 2.4, b - 1.4, 2.4)
    arrow(ax, xs[0], y0 - 0.75, xs[0], 2.4 + 0.75)
    ax.text(7, 0.75, "All-zero chromosome -> repaired by setting one random gene to 1 (fitness of an empty subset is 0).   "
            "Higher fitness = more accurate tree with fewer features.   The test set is never used during the search.",
            ha="center", fontsize=9, color=COLORS["neutral"])
    ax.set_title("Encoding and Fitness Function", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "flowchart_encoding_fitness.png")
    plt.show()


ga_flowchart()
encoding_fitness_diagram()
