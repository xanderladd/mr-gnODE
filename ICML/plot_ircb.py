"""IRCB summary figure (2026-12-24): per task
  A  cut-one-channel loss of the target's R^2, true vs absent pathways (each dot = pathway x fit, both Occam arms)
  B  same for the linear Granger baseline (its own scale)
  C  strength ranking on TRUE pathways: Spearman vs IRCB's true dynamic effectome (ours per fit; Granger one value)
  D  communication fidelity: ours vs model-free floors (source PCs, white noise)
  python plot_ircb.py  -> runs/ircb_summary.png
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import synth

TASKS = ["cts_dm_1", "cts_ctxt_dm_1", "cts_dly_go", "cts_dms", "delayed_memory"]
NAMES = {"cts_dm_1": "dm_1", "cts_ctxt_dm_1": "ctxt_dm_1", "cts_dly_go": "dly_go", "cts_dms": "dms",
         "delayed_memory": "delayed\nmemory"}
C_TRUE, C_ABS, C_GR, C_FLOOR = "#2a6fbb", "#b8b8b8", "#d08a2c", "#7a7a7a"
J = lambda f: json.load(open(os.path.join(RUNS, f))) if os.path.exists(os.path.join(RUNS, f)) else None


def main():
    tasks = [t for t in TASKS if J(f"ircb_cut_{t}.json")]
    st = J("ircb_strength_dyn.json") or {}
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    rng = np.random.default_rng(0)
    for i, t in enumerate(tasks):
        g = {tuple(x) for x in synth.load(f"ircb_{t}")["meta"]["graph"]}
        cut = J(f"ircb_cut_{t}.json")
        for r in cut.values():
            for s, tg, v in r["rows"]:
                ax[0].scatter(i + (0.18 if (s, tg) in g else -0.18) + rng.uniform(-.08, .08), v, s=9,
                              color=C_TRUE if (s, tg) in g else C_ABS, lw=0)
        gr = J(f"ircb_granger_{t}.json")
        if gr:
            for s, tg, v in gr["rows"]:
                ax[1].scatter(i + (0.18 if (s, tg) in g else -0.18) + rng.uniform(-.06, .06), v, s=14,
                              color=C_TRUE if (s, tg) in g else C_ABS, lw=0)
        if t in st and "cut" in st[t]:
            v = list(st[t]["cut"].values())
            ax[2].scatter(i + rng.uniform(-.1, .1, len(v)), v, s=14, color=C_TRUE, lw=0, label="MR-gnODE cut loss" if i == 0 else None)
            ax[2].scatter(i + 0.3, st[t]["granger"], marker="D", s=30, facecolor="none", edgecolor=C_GR, label="Granger ΔR²" if i == 0 else None)
            if "granger_contrib" in st[t]:
                ax[2].scatter(i + 0.3, st[t]["granger_contrib"], marker="D", s=30, color=C_GR, label="Granger contribution size" if i == 0 else None)
        ev = J(f"ircb_eval_{t}.json"); bl = J(f"ircb_baseline_{t}.json")
        if ev and bl:
            k = "communication|communication fidelity"
            ours = [r["scores"]["m"][k] for arm in ("closed_sh0", "closedsc_sh2") for r in ev.get(arm, {}).values()]
            ax[3].scatter(i + rng.uniform(-.1, .1, len(ours)), ours, s=14, color=C_TRUE, lw=0, label="MR-gnODE" if i == 0 else None)
            ax[3].scatter(i + 0.3, bl["srcpc"][k], marker="s", s=30, color=C_FLOOR, label="copy source (4 PCs)" if i == 0 else None)
            ax[3].scatter(i + 0.3, bl["noise"][k], marker="x", s=30, color=C_FLOOR, label="white noise" if i == 0 else None)
    titles = ["MR-gnODE: R² lost by target when one\nchannel is cut (blue true, grey absent)",
              "Linear Granger: R² lost when a source\nis dropped (blue true, grey absent)",
              "Strength ranking of true pathways\n(Spearman vs true dynamic effect;\nDM has only 3 true pathways)",
              "Communication fidelity\n(IRCB linear decoder)"]
    for a, ti in zip(ax, titles):
        a.set_xticks(range(len(tasks))); a.set_xticklabels([NAMES[t] for t in tasks], fontsize=8)
        a.set_title(ti, fontsize=9); a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#eeeeee", lw=0.8); a.set_axisbelow(True)
    ax[0].set_ylabel("ΔR² of target"); ax[1].set_ylabel("ΔR² of target (Granger)")
    ax[2].axhline(0, color="#999999", lw=0.8); ax[2].set_ylim(-1, 1); ax[2].legend(fontsize=7, frameon=False, loc="lower left")
    ax[3].legend(fontsize=7, frameon=False, loc="lower left"); ax[3].set_ylim(-0.2, 1.02)
    fig.tight_layout()
    f = os.path.join(RUNS, "ircb_summary.png"); fig.savefig(f, dpi=150); print("wrote", f)


if __name__ == "__main__":
    main()
