"""Baseline comparison (2026-12-24).
  A  toy nets: how much each method says the fit depends on communication, vs truth
     ours = reliance of the Occam-chosen fit (2026-12-23 loop: common .03, nocomm ~0, chain .64, comm .81; relay .22)
     mp-srSLDS = one-step R^2 lost when cross-area dynamics blocks are zeroed (relative); RRR = test R^2 from sources
     alone; Granger = share of explained variance carried by sources
  B  IRCB norm effectome Pearson (official evaluator): ours (Occam arm, mean of fits) vs RRR vs mp-srSLDS vs floors
  C  IRCB activity R^2
  python plot_baselines.py -> runs/baselines_summary.png
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

J = lambda f: json.load(open(os.path.join(RUNS, f))) if os.path.exists(os.path.join(RUNS, f)) else None
NETS = ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm", "relay_n05"]
NETN = ["common\ndrive", "no\ncomm", "chain", "comm", "relay"]
TRUTH = [0, 0, .74, .89, 1.0]
OURS = [.03, .00, .64, .81, .22]
TASKS = ["cts_dm_1", "cts_ctxt_dm_1", "cts_dly_go", "cts_dms", "delayed_memory"]
TN = ["dm_1", "ctxt_dm_1", "dly_go", "dms", "delayed\nmemory"]
COL = {"ours": "#2a6fbb", "mp-srSLDS": "#c0504d", "RRR": "#d08a2c", "Granger": "#6b8e23"}


def toy_vals():
    g, r = J("toy_granger.json") or {}, J("rrr_toy.json") or {}
    v = {"ours": OURS, "mp-srSLDS": [], "RRR": [], "Granger": []}
    for n in NETS:
        m = J(f"mpslds_toy_{n}.json")
        v["mp-srSLDS"].append(m["result"]["mean_reliance"] if m else np.nan)
        v["RRR"].append(r[n]["mean_r2_from_sources"] if n in r else np.nan)
        v["Granger"].append(g[n]["no_inputs"]["mean_reliance"] if n in g else np.nan)
    return v


def ircb_vals(key):
    out = {"ours": [], "RRR": [], "mp-srSLDS": [], "copy source": []}
    for t in TASKS:
        ev = J(f"ircb_eval_{t}.json")
        arm = "closedsc_sh2" if ev["occam"]["z"] > 1.5 else "closed_sh0"
        out["ours"].append(np.mean([x["scores"]["m"][key] for x in ev[arm].values()]))
        for name, f in (("RRR", f"rrr_ircb_{t}.json"), ("mp-srSLDS", f"mpslds_ircb_{t}.json")):
            d = J(f); out[name].append(d["scores"].get(key, np.nan) if d else np.nan)
        b = J(f"ircb_baseline_{t}.json"); out["copy source"].append(b["srcpc"].get(key, np.nan) if b and "activity" not in key else np.nan)
    return out


def main():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    v = toy_vals(); x = np.arange(len(NETS)); w = 0.18
    ax[0].bar(x, TRUTH, 0.9, color="#eeeeee", edgecolor="#999999", lw=0.8, label="truth", zorder=1)
    for k, (name, vals) in enumerate(v.items()):
        ax[0].bar(x + (k - 1.5) * w, vals, w * 0.9, color=COL[name], label=name, zorder=2)
    ax[0].set_xticks(x); ax[0].set_xticklabels(NETN, fontsize=8)
    ax[0].set_ylabel("dependence on communication"); ax[0].set_ylim(-0.05, 1.1)
    ax[0].set_title("Toy nets: how much communication each method infers\n(grey box = truth; common drive and no comm should be 0)", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    for a, key, ti in ((ax[1], "communication|norm effectome pearson", "IRCB: pathway strength\n(norm effectome Pearson)"),
                       (ax[2], "all|activity r2", "IRCB: activity R²")):
        d = ircb_vals(key); xt = np.arange(len(TASKS))
        for k, name in enumerate(["ours", "RRR", "mp-srSLDS"]):
            a.scatter(xt + (k - 1) * 0.2, d[name], s=36, color=COL[name], label=name, zorder=3)
        if not all(np.isnan(d["copy source"])):
            a.scatter(xt + 0.35, d["copy source"], marker="s", s=24, color="#7a7a7a", label="copy source (4 PCs)")
        a.set_xticks(xt); a.set_xticklabels(TN, fontsize=8); a.set_title(ti, fontsize=9); a.set_ylim(-0.3, 1.02)
        a.axhline(0, color="#bbbbbb", lw=0.8)
        a.legend(fontsize=7, frameon=False, loc="lower left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True)
    fig.tight_layout()
    f = os.path.join(RUNS, "baselines_summary.png"); fig.savefig(f, dpi=150); print("wrote", f)


if __name__ == "__main__":
    main()
