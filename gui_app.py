import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path


import numpy as np
import matplotlib
import matplotlib.image as mpimg
matplotlib.use("TkAgg")


from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import ga_core

ROOT = Path(__file__).resolve().parent
VIS = ROOT / "visualization"

SELECTION = {"Tournament": "tournament", "Roulette Wheel": "roulette", "Rank": "rank"}
CROSSOVER = {"One-Point": "onePoint", "Two-Point": "twoPoint", "Uniform": "uniform"}
MUTATION = {"Bit Flip": "bitflip", "Random": "random"}
SURVIVOR = {"Generational": "generational", "Steady-State": "steadyState", "Mu + Lambda": "muPlusLambda"}

ADVANCED = [("Population size", "pop", 30, 4, 500), ("Generations", "gen", 30, 1, 500),
            ("Crossover rate", "cr", 0.8, 0.0, 1.0), ("Mutation rate", "mr", 0.02, 0.0, 1.0),
            ("Elitism (best kept)", "el", 2, 0, 50), ("Feature penalty (alpha)", "alpha", 0.01, 0.0, 1.0),("Random seed", "seed", 42, 0, 10 ** 6)]

GREEN, BLUE, GREY = "#2E7D32", "#1F77B4", "#555555"
HISTORY_FILE = VIS / "gui_history.json"
HIST_COLS = (("#", 34), ("Time", 124), ("Source", 104), ("Selection", 112), ("Crossover", 80), ("Mutation", 70),
             ("Survivor", 96),
             ("Pop", 44), ("Gen", 44), ("CR", 44), ("MR", 50), ("Elitism", 54), ("Alpha", 50), ("Seed", 54),
             ("Best fitness", 82), ("Features", 64), ("Acc before", 76), ("Acc after", 72), ("Precision", 70),("Recall", 64), ("F1", 64),
             ("Train CV acc", 84), ("Run time (s)", 84))


class App:
    
    
    def __init__(self, root):
        self.root = root
        root.title("GA Feature Selection")
        root.geometry("1080x780")
        root.minsize(1000, 740)
        
        
        self.q = queue.Queue()
        self.worker = None
        self.stop_flag = threading.Event()
        self.history = []
        self.v = {}
        self.source = "Manual"
        self.runs = self._load_runs()
        
        self._build()
        self._refresh_history()



    def _build(self):
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="Genetic Algorithm - Feature Selection for a Decision Tree", font=("TkDefaultFont", 15, "bold")).pack(anchor="w")
        ttk.Label(main, foreground=GREY, wraplength=900, text=(
            "The algorithm searches for a small group of features that still classifies breast-cancer "
            "tumours well. Choose the methods, press Run, and compare the accuracy before and after.")
                  ).pack(anchor="w", pady=(2, 10))

        row = ttk.Frame(main)
        row.pack(fill="x")
        for title, key, options, default in (("Selection", "sel", SELECTION, "Tournament"),("Crossover", "cro", CROSSOVER, "One-Point"),
                                             ("Mutation", "mut", MUTATION, "Bit Flip"),("Survivor selection", "surv", SURVIVOR, "Generational")):
            box = ttk.Frame(row)
            box.pack(side="left", padx=(0, 14))
            ttk.Label(box, text=title).pack(anchor="w")
            self.v[key] = tk.StringVar(value=default)
            ttk.Combobox(box, textvariable=self.v[key], values=list(options), state="readonly", width=15).pack()
            
            
        self.btn_run = ttk.Button(row, text="Run", width=12, command=self.start)
        self.btn_run.pack(side="left", padx=(6, 6), pady=(16, 0))
        self.btn_stop = ttk.Button(row, text="Stop", width=8, command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", pady=(16, 0))

        cases = self._find_test_cases()
        if cases:
            crow = ttk.Frame(main)
            crow.pack(fill="x", pady=(10, 0))
            ttk.Label(crow, text="Saved test cases:").pack(side="left", padx=(0, 8))
            for name, case in cases:
                ttk.Button(crow, text=name, command=lambda n=name, c=case: self._run_test_case(n, c)
                           ).pack(side="left", padx=(0, 6))

        self.show_adv = tk.BooleanVar(value=False)
        ttk.Checkbutton(main, text="Advanced settings", variable=self.show_adv, command=self._toggle_adv
                        ).pack(anchor="w", pady=(10, 0))
        holder = ttk.Frame(main)
        holder.pack(anchor="w")
        self.adv = ttk.Frame(holder)
        self.limits = {}
        for i, (label, key, default, lo, hi) in enumerate(ADVANCED):
            self.v[key] = tk.StringVar(value=str(default))
            self.limits[key] = (lo, hi, label, isinstance(default, int))
            cell = ttk.Frame(self.adv)
            cell.grid(row=0, column=i, padx=(0, 10), pady=4)
            ttk.Label(cell, text=label, font=("TkDefaultFont", 8)).pack(anchor="w")
            ttk.Entry(cell, textvariable=self.v[key], width=9).pack()

        self.progress = ttk.Progressbar(main, mode="determinate")
        self.progress.pack(fill="x", pady=(10, 2))
        self.status = tk.StringVar(value="Ready. Press Run.")
        ttk.Label(main, textvariable=self.status, foreground=GREY).pack(anchor="w")

        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill="both", expand=True, pady=(8, 0))
        body = ttk.Frame(self.tabs, padding=(0, 8, 0, 0))
        self.tabs.add(body, text="Results")
        hist_tab = ttk.Frame(self.tabs, padding=(0, 8, 0, 0))
        self.tabs.add(hist_tab, text="History")
        self._build_history(hist_tab)
        ana_tab = ttk.Frame(self.tabs, padding=(0, 8, 0, 0))
        self.tabs.add(ana_tab, text="Analysis")
        self._build_analysis(ana_tab)
        charts_tab = ttk.Frame(self.tabs, padding=(0, 8, 0, 0))
        self.tabs.add(charts_tab, text="Saved charts")
        self._build_charts(charts_tab)
        self.tabs.bind("<<NotebookTabChanged>>", lambda e: self._on_tab())
        self.fig = Figure(figsize=(5.0, 3.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self._reset_plot()
        
        
        res = ttk.Frame(body, padding=(14, 0, 0, 0))
        res.pack(side="right", fill="y")
        
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        self.headline = tk.StringVar(value="Result will appear here")
        
        ttk.Label(res, textvariable=self.headline, font=("TkDefaultFont", 13, "bold"), foreground=GREEN, wraplength=340, justify="left").pack(anchor="w")
        ttk.Label(res, text="Decision Tree - test results", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(10, 2))
        
        cols = ("Metric", "All features", "Selected", "Change")
        self.table = ttk.Treeview(res, columns=cols, show="headings", height=4)
        
        for c, w in zip(cols, (105, 90, 80, 70)):
            self.table.heading(c, text=c)
            self.table.column(c, width=w, anchor="center")
            
            
        self.table.pack(fill="x")
        self.extra = tk.StringVar(value="")
        ttk.Label(res, textvariable=self.extra, font=("TkDefaultFont", 9, "bold"), wraplength=340, justify="left"
                  ).pack(anchor="w", pady=(4, 0))
        self.note = tk.StringVar(value="")
        ttk.Label(res, textvariable=self.note, foreground=GREY, wraplength=340, justify="left" ).pack(anchor="w", pady=(4, 0))
        ttk.Label(res, text="Selected features", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(10, 2))
        box = ttk.Frame(res)
        box.pack(fill="both", expand=True)
        
        
        sb = ttk.Scrollbar(box, orient="vertical")
        
        
        self.txt = tk.Text(box, height=8, width=36, state="disabled", wrap="none", yscrollcommand=sb.set)
        sb.configure(command=self.txt.yview)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        ttk.Button(res, text="Open saved charts folder", command=self._open_folder).pack(anchor="w", pady=(8, 0))




    def _build_history(self, tab):
        ttk.Label(tab, foreground=GREY, text=("Every finished run is saved here. Select one or more rows to compare their best-fitness curves: " "double-click a row to load its inputs.")).pack(anchor="w")
        top = ttk.Frame(tab)
        top.pack(fill="x", pady=(4, 0))
        cols = [c for c, _ in HIST_COLS]
        self.htable = ttk.Treeview(top, columns=cols, show="headings", height=6, selectmode="extended")
        
        
        for c, w in HIST_COLS:
            self.htable.heading(c, text=c)
            self.htable.column(c, width=w, minwidth=w, anchor="center", stretch=False)
            
            
        ys = ttk.Scrollbar(top, orient="vertical", command=self.htable.yview)
        xs = ttk.Scrollbar(top, orient="horizontal", command=self.htable.xview)
        
        
        self.htable.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.htable.grid(row=0, column=0, sticky="nsew")
        
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)
        
        
        self.htable.bind("<<TreeviewSelect>>", lambda e: (self._plot_compare(), self._plot_analysis()))
        self.htable.bind("<Double-1>", lambda e: self._load_selected_inputs())

        btns = ttk.Frame(tab)
        btns.pack(fill="x", pady=(6, 0))
        
        ttk.Button(btns, text="Load inputs", command=self._load_selected_inputs).pack(side="left")
        ttk.Button(btns, text="Delete selected", command=self._delete_selected).pack(side="left", padx=6)
        ttk.Button(btns, text="Clear all", command=self._clear_history).pack(side="left")
        
        
        self.hcount = tk.StringVar(value="")
        ttk.Label(btns, textvariable=self.hcount, foreground=GREY).pack(side="right")

        self.hfig = Figure(figsize=(5.0, 2.6), dpi=100)
        self.hax = self.hfig.add_subplot(111)
        self.hcanvas = FigureCanvasTkAgg(self.hfig, master=tab)
        self.hcanvas.get_tk_widget().pack(fill="both", expand=True, pady=(6, 0))
        self._plot_compare()

    def _toggle_adv(self):
        if self.show_adv.get():
            self.adv.pack(anchor="w")
        else:
            self.adv.pack_forget()

    def _reset_plot(self, title="Search progress"):
        
        
        self.ax.clear()
        self.ax.set_title(title, fontsize=10, fontweight="bold")
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Fitness (higher is better)")
        self.ax.grid(alpha=0.3)
        
        
        self.line_best, = self.ax.plot([], [], color=GREEN, marker="o", ms=3, lw=2, label="Best")
        self.line_avg, = self.ax.plot([], [], color=BLUE, marker="s", ms=3, lw=1.5, label="Average")
        self.ax.legend(loc="lower right", fontsize=8)
        self.fig.tight_layout()

    def _read_params(self):
        out = {}
        for key, (lo, hi, name, is_int) in self.limits.items():
            raw = self.v[key].get().strip()
            
            
            try:
                val = int(raw) if is_int else float(raw)
            except ValueError:
                raise ValueError(f"'{name}' must be a {'whole number' if is_int else 'number'}.")
            if not lo <= val <= hi:
                raise ValueError(f"'{name}' must be between {lo} and {hi}.")
            out[key] = val
            
        if out["el"] >= out["pop"]:
            raise ValueError("'Elitism' must be smaller than 'Population size'.")
        return out



    def start(self, source="Manual"):
        if self.worker and self.worker.is_alive():
            return
        try:
            prm = self._read_params()
        except ValueError as e:
            messagebox.showerror("Please check the settings", str(e))
            return
        cfg = dict(selection=SELECTION[self.v["sel"].get()], crossover=CROSSOVER[self.v["cro"].get()],
                   mutation=MUTATION[self.v["mut"].get()], survivor=SURVIVOR[self.v["surv"].get()],
                   seed=prm["seed"], pop_size=prm["pop"],
                   generations=prm["gen"], crossover_rate=prm["cr"], mutation_rate=prm["mr"], elitism=prm["el"])
        self.history = []
        self.source = source
        self.inputs = dict(sel=self.v["sel"].get(), cro=self.v["cro"].get(), mut=self.v["mut"].get(),surv=self.v["surv"].get(), **prm)
        self.stop_flag.clear()
        
        
        self.table.delete(*self.table.get_children())
        self._set_text("")
        self.headline.set("Running ...")
        self.note.set("")
        
        
        
        self._reset_plot(f"{self.v['sel'].get()} / {self.v['cro'].get()} / {self.v['mut'].get()} / {self.v['surv'].get()}")
        self.canvas.draw_idle()
        
        self.progress.configure(maximum=prm["gen"], value=0)
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.status.set("Loading data and starting ...")
        self.worker = threading.Thread(target=self._work, args=(cfg, prm["alpha"]), daemon=True)
        self.worker.start()
        self.root.after(100, self._poll)


    def stop(self):
        self.stop_flag.set()
        self.status.set("Stopping after the current generation ...")


    def _work(self, cfg, alpha):
        
        try:
            problem = ga_core.FeatureSelectionProblem(classifier="tree", alpha=alpha)
            t0 = time.perf_counter()
            best, fit, hist = ga_core.run_ga(problem, callback=lambda r: self.q.put(("gen", r)), should_stop=self.stop_flag.is_set, **cfg)
            run_time = time.perf_counter() - t0
            train_cv = fit + alpha * best.sum() / problem.n_features
            train_cv_all = problem.baseline_cv_accuracy()
            
            after = problem.evaluate_on_test(best)
            before = problem.evaluate_on_test(np.ones(problem.n_features, dtype=int))
            self.q.put(("done", dict(best=best, fit=fit, names=problem.feature_names, before=before, after=after, n=problem.n_features, stopped=self.stop_flag.is_set(), gens=len(hist),
                                     run_time=run_time, train_cv=float(train_cv), train_cv_all=float(train_cv_all))))
        except Exception as e:
            self.q.put(("error", str(e)))


    def _poll(self):
        
        try:
            
            
            while True:
                kind, data = self.q.get_nowait()
                if kind == "gen":
                    self.history.append(data)
                    g = [h["generation"] for h in self.history]
                    
                    self.line_best.set_data(g, [h["best_fitness"] for h in self.history])
                    self.line_avg.set_data(g, [h["avg_fitness"] for h in self.history])
                    self.ax.relim()
                    self.ax.autoscale_view()
                    self.canvas.draw_idle()
                    self.progress.configure(value=len(self.history))
                    self.status.set(f"Generation {data['generation'] + 1}: best fitness {data['best_fitness']:.4f}, "
                                    f"{data['n_features']} features")
                elif kind == "done":
                    
                    self._finish(data)
                    return
                
                elif kind == "error":
                    self.btn_run.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    self.headline.set("Something went wrong")
                    self.status.set("Error.")
                    messagebox.showerror("Error", data)
                    return
                
        except queue.Empty:
            pass
        
        
        self.root.after(100, self._poll)



    def _finish(self, d):
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        mask = d["best"].astype(bool)
        k, n = int(mask.sum()), d["n"]
        self.status.set(("Stopped early. " if d["stopped"] else "Done. ") + f"{d['gens']} generations in {d['run_time']:.1f} s.")
        self.headline.set(f"{k} of {n} features kept\n({(1 - k / n) * 100:.0f}% fewer)")
        before, after = d["before"]["Decision Tree"], d["after"]["Decision Tree"]
        for key, label in (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")):
            b, a = before[key] * 100, after[key] * 100
            self.table.insert("", "end", values=(label, f"{b:.2f}%", f"{a:.2f}%", f"{a - b:+.2f}%"))
        self.note.set("" + ("\nNote: a small change is normal; the test set is 114 patients, "if after["accuracy"] < before["accuracy"] else ""))
        
        self._set_text("\n".join(f"{i + 1:>2}. {nm}" for i, nm in enumerate(d["names"][mask])))
        self.extra.set(f"Run time: {d['run_time']:.1f} s\n"
                       f"Training (5-fold CV) accuracy: {d['train_cv'] * 100:.2f}% selected  |  "
                       f"{d['train_cv_all'] * 100:.2f}% all features\n"
                       f"Test accuracy: {after['accuracy'] * 100:.2f}% selected  |  {before['accuracy'] * 100:.2f}% all features")
        self._add_run(d, before, after, k, n)


    def _find_test_cases(self):
        cases = []
        for f in sorted(VIS.glob("experiment_*_best.json")):
            try:
                c = json.load(open(f))
                ops, ga = c["operators"], c["ga_params"]
                case = dict(sel=self._label(SELECTION, ops["selection"]), cro=self._label(CROSSOVER, ops["crossover"]),
                            mut=self._label(MUTATION, ops["mutation"]),
                            surv=self._label(SURVIVOR, ga.get("survivor", "generational")), pop=ga["pop_size"], gen=ga["generations"],
                            cr=ga["crossover_rate"], mr=ga["mutation_rate"], el=ga["elitism"],
                            alpha=c.get("alpha", 0.01), seed=c.get("best_seed", 42))
            except Exception:
                continue
            cases.append((f"Experiment {c.get('experiment', len(cases) + 1)}", case))
        return cases

    @staticmethod
    def _label(mapping, key):
        return next(lbl for lbl, k in mapping.items() if k == key)

    def _apply_inputs(self, inp):
        for key in ("sel", "cro", "mut"):
            self.v[key].set(inp[key])
        self.v["surv"].set(inp.get("surv", "Generational"))
        for key in self.limits:
            if key in inp:
                self.v[key].set(str(inp[key]))
        if not self.show_adv.get():
            self.show_adv.set(True)
            self._toggle_adv()

    def _run_test_case(self, name, case):
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Busy", "Please wait for the current run to finish or press Stop.")
            return
        self._apply_inputs(case)
        self.tabs.select(0)
        self.start(source=name)

    def _load_runs(self):
        try:
            return json.load(open(HISTORY_FILE))
        except Exception:
            return []

    def _save_runs(self):
        try:
            VIS.mkdir(exist_ok=True)
            with open(HISTORY_FILE, "w") as f:
                json.dump(self.runs, f, indent=1)
        except Exception as e:
            messagebox.showwarning("History", f"Could not save the history file:\n{e}")

    def _add_run(self, d, before, after, k, n):
        rid = max((r["id"] for r in self.runs), default=0) + 1
        self.runs.append(dict(
            id=rid, time=time.strftime("%Y-%m-%d %H:%M"), source=self.source, inputs=self.inputs,
            fitness=float(d["fit"]), k=k, n=n, gens=d["gens"], stopped=bool(d["stopped"]),
            before={m: float(before[m]) for m in ("accuracy", "precision", "recall", "f1")},
            after={m: float(after[m]) for m in ("accuracy", "precision", "recall", "f1")},
            features=[str(x) for x in d["names"][d["best"].astype(bool)]],
            best_curve=[h["best_fitness"] for h in self.history],
            avg_curve=[h["avg_fitness"] for h in self.history],
            run_time=float(d["run_time"]), train_cv=d["train_cv"], train_cv_all=d["train_cv_all"]))
        self._save_runs()
        self._refresh_history()
        self.htable.selection_set(str(rid))
        self.htable.see(str(rid))

    def _refresh_history(self):
        self.htable.delete(*self.htable.get_children())
        for r in self.runs:
            i, a, b = r["inputs"], r["after"], r["before"]
            self.htable.insert("", "end", iid=str(r["id"]), values=(
                r["id"], r["time"], r["source"] + (" (stopped)" if r.get("stopped") else ""), i["sel"], i["cro"],
                i["mut"], i.get("surv", "Generational"), i["pop"], i["gen"], i["cr"], i["mr"], i["el"], i["alpha"], i["seed"],
                f"{r['fitness']:.4f}", f"{r['k']}/{r['n']}", f"{b['accuracy'] * 100:.2f}%",
                f"{a['accuracy'] * 100:.2f}%", f"{a['precision'] * 100:.2f}%", f"{a['recall'] * 100:.2f}%",
                f"{a['f1'] * 100:.2f}%",
                f"{r['train_cv'] * 100:.2f}%" if "train_cv" in r else "-",
                f"{r['run_time']:.1f}" if "run_time" in r else "-"))
        self.hcount.set(f"{len(self.runs)} saved run(s)")
        self._plot_compare()
        self._plot_analysis()

    def _build_analysis(self, tab):
        ttk.Label(tab, foreground=GREY, text=(
            "Execution time and training vs test accuracy of the runs selected in the History tab "
            "(all runs if none is selected).")).pack(anchor="w")
        self.afig = Figure(figsize=(5.0, 3.6), dpi=100)
        self.aax_time = self.afig.add_subplot(121)
        self.aax_acc = self.afig.add_subplot(122)
        self.acanvas = FigureCanvasTkAgg(self.afig, master=tab)
        self.acanvas.get_tk_widget().pack(fill="both", expand=True, pady=(6, 0))
        self._plot_analysis()

    def _plot_analysis(self):
        if not hasattr(self, "afig"):
            return
        runs = [r for r in (self._selected_runs() or self.runs) if "run_time" in r]
        for ax in (self.aax_time, self.aax_acc):
            ax.clear()
            ax.grid(alpha=0.3, axis="y")
        self.aax_time.set_title("Execution time per run", fontsize=10, fontweight="bold")
        self.aax_time.set_ylabel("Seconds")
        self.aax_acc.set_title("Training (CV) vs test accuracy", fontsize=10, fontweight="bold")
        self.aax_acc.set_ylabel("Accuracy (%)")
        if not runs:
            for ax in (self.aax_time, self.aax_acc):
                ax.text(0.5, 0.5, "Finish a run to see it here", ha="center", va="center",
                        transform=ax.transAxes, color=GREY)
            self.afig.tight_layout()
            self.acanvas.draw_idle()
            return
        labels = [f"#{r['id']}" for r in runs]
        x = np.arange(len(runs))
        bars = self.aax_time.bar(x, [r["run_time"] for r in runs], color=BLUE, alpha=0.8)
        for b, r in zip(bars, runs):
            self.aax_time.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['run_time']:.1f}",
                               ha="center", va="bottom", fontsize=7)
        self.aax_time.set_xticks(x, labels, fontsize=8)
        train = [r["train_cv"] * 100 for r in runs]
        test = [r["after"]["accuracy"] * 100 for r in runs]
        self.aax_acc.bar(x - 0.2, train, 0.4, color=GREEN, alpha=0.8, label="Training (5-fold CV)")
        self.aax_acc.bar(x + 0.2, test, 0.4, color="#DD8452", alpha=0.8, label="Test")
        self.aax_acc.axhline(runs[-1]["train_cv_all"] * 100, color=GREEN, ls="--", lw=1, label="Training, all features")
        self.aax_acc.axhline(runs[-1]["before"]["accuracy"] * 100, color="#DD8452", ls="--", lw=1, label="Test, all features")
        lo = min(train + test + [runs[-1]["before"]["accuracy"] * 100]) - 3
        self.aax_acc.set_ylim(lo, 100)
        self.aax_acc.set_xticks(x, labels, fontsize=8)
        self.aax_acc.legend(fontsize=7, loc="lower right")
        self.afig.tight_layout()
        self.acanvas.draw_idle()

    def _build_charts(self, tab):
        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Label(top, text="Chart:").pack(side="left")
        self.chart_var = tk.StringVar()
        self.chart_box = ttk.Combobox(top, textvariable=self.chart_var, state="readonly", width=48)
        self.chart_box.pack(side="left", padx=6)
        self.chart_box.bind("<<ComboboxSelected>>", lambda e: self._show_chart())
        ttk.Button(top, text="Refresh list", command=self._refresh_charts).pack(side="left")
        self.cfig = Figure(figsize=(5.0, 3.6), dpi=100)
        self.cax = self.cfig.add_axes([0, 0, 1, 1])
        self.cax.axis("off")
        self.ccanvas = FigureCanvasTkAgg(self.cfig, master=tab)
        self.ccanvas.get_tk_widget().pack(fill="both", expand=True, pady=(6, 0))
        self._refresh_charts()

    def _refresh_charts(self):
        names = sorted(p.name for p in VIS.glob("*.png")) if VIS.exists() else []
        self.chart_box.configure(values=names)
        if names and self.chart_var.get() not in names:
            self.chart_var.set(next((n for n in names if n.startswith("flowchart")), names[0]))
        self._show_chart()

    def _show_chart(self):
        self.cax.clear()
        self.cax.axis("off")
        name = self.chart_var.get()
        if name and (VIS / name).exists():
            try:
                self.cax.imshow(mpimg.imread(VIS / name))
            except Exception as e:
                self.cax.text(0.5, 0.5, f"Could not open {name}: {e}", ha="center", va="center", color=GREY)
        else:
            self.cax.text(0.5, 0.5, "No charts found. Run geneticAlgorithm.ipynb first.",
                          ha="center", va="center", color=GREY)
        self.ccanvas.draw_idle()

    def _on_tab(self):
        tab = self.tabs.index(self.tabs.select())
        if tab == 2:
            self._plot_analysis()
        elif tab == 3:
            self._refresh_charts()

    def _selected_runs(self):
        ids = {int(x) for x in self.htable.selection()}
        return [r for r in self.runs if r["id"] in ids]

    def _plot_compare(self):
        self.hax.clear()
        self.hax.set_title("Best fitness per generation - selected runs", fontsize=10, fontweight="bold")
        self.hax.set_xlabel("Generation")
        self.hax.set_ylabel("Best fitness")
        self.hax.grid(alpha=0.3)
        sel = self._selected_runs()
        for r in sel:
            i = r["inputs"]
            self.hax.plot(range(len(r["best_curve"])), r["best_curve"], marker="o", ms=2, lw=1.6,
                          label=f"#{r['id']} {i['sel']} / {i['cro']} / {i['mut']} / {i.get('surv', 'Generational')} "
                                f"(pop={i['pop']}, el={i['el']}, seed={i['seed']})")
        if sel:
            self.hax.legend(loc="lower right", fontsize=7)
        else:
            self.hax.text(0.5, 0.5, "Select runs in the table to compare them", ha="center", va="center",
                          transform=self.hax.transAxes, color=GREY)
        self.hfig.tight_layout()
        self.hcanvas.draw_idle()

    def _load_selected_inputs(self):
        sel = self._selected_runs()
        if not sel:
            messagebox.showinfo("History", "Select a run first.")
            return
        self._apply_inputs(sel[0]["inputs"])
        self.status.set(f"Loaded the inputs of run #{sel[0]['id']}. Press Run to repeat it.")

    def _delete_selected(self):
        ids = {r["id"] for r in self._selected_runs()}
        if not ids:
            return
        self.runs = [r for r in self.runs if r["id"] not in ids]
        self._save_runs()
        self._refresh_history()

    def _clear_history(self):
        if self.runs and messagebox.askyesno("History", "Delete all saved runs?"):
            self.runs = []
            self._save_runs()
            self._refresh_history()

    def _set_text(self, s):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", s)
        self.txt.configure(state="disabled")

    def _open_folder(self):
        VIS.mkdir(exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(VIS)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(VIS)])
            else:
                subprocess.Popen(["xdg-open", str(VIS)])
        except Exception as e:
            messagebox.showinfo("Charts folder", f"Charts are saved in:\n{VIS}\n\n({e})")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
