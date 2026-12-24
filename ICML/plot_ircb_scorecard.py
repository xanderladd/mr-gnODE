"""IRCB score card (official evaluator metrics): our Occam-chosen arm per task, every fit, vs model-free floors.
python plot_ircb_scorecard.py -> runs/ircb_scorecard.png"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

TASKS = ["cts_dm_1", "cts_ctxt_dm_1", "cts_dly_go", "cts_dms", "delayed_memory"]
NAMES = ["dm_1", "ctxt_dm_1", "dly_go", "dms", "delayed\nmemory"]
METRICS = [("all|activity r2 held-out", "Activity R²\n(held-out neurons)"),
           ("communication|communication fidelity", "Communication\nfidelity"),
           ("communication|communication specificity", "Communication\nspecificity"),
           ("communication|norm effectome pearson", "Norm effectome\n(Pearson)"),
           ("communication|dynamic effectome pearson", "Dynamic effectome\n(Pearson)")]
BLUE, GREY = "#2a6fbb", "#7a7a7a"
J = lambda f: json.load(open(os.path.join(RUNS, f)))

fig, ax = plt.subplots(1, len(METRICS), figsize=(15, 3.6), sharey=False)
rng = np.random.default_rng(0)
for i, t in enumerate(TASKS):
    ev = J(f"ircb_eval_{t}.json"); bl = J(f"ircb_baseline_{t}.json")
    arm = "closedsc_sh2" if ev["occam"]["z"] > 1.5 else "closed_sh0"
    for a, (k, _) in zip(ax, METRICS):
        v = [r["scores"]["m"][k] for r in ev[arm].values() if k in r["scores"]["m"]]
        a.scatter(i + rng.uniform(-.1, .1, len(v)), v, s=14, color=BLUE, lw=0, zorder=3,
                  label="MR-gnODE (each fit)" if i == 0 else None)
        a.plot([i - .2, i + .2], [np.mean(v)] * 2, color=BLUE, lw=2, zorder=3)
        if k in bl["srcpc"] and "activity" not in k:
            a.scatter(i + .32, bl["srcpc"][k], marker="s", s=28, color=GREY, label="copy source (4 PCs)" if i == 0 else None)
            a.scatter(i + .32, bl["noise"][k], marker="x", s=28, color=GREY, label="white noise" if i == 0 else None)
    if arm == "closedsc_sh2":
        ax[0].annotate("shared input\nkept", (i, 0.75), ha="center", fontsize=7, color=GREY)
for a, (_, ti) in zip(ax, METRICS):
    a.set_xticks(range(len(TASKS))); a.set_xticklabels(NAMES, fontsize=8)
    a.set_title(ti, fontsize=9); a.set_ylim(-0.2, 1.02)
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True)
h, l = ax[3].get_legend_handles_labels(); ax[0].legend(h, l, fontsize=7, frameon=False, loc="center left")
fig.suptitle("IRCB official metrics, Occam-chosen arm (d = 32); higher is better, 1 = perfect", fontsize=10)
fig.tight_layout()
f = os.path.join(RUNS, "ircb_scorecard.png"); fig.savefig(f, dpi=150); print("wrote", f)
