"""Step-1 (VI over initial states) figure.

Row A  VI vs step-0 deterministic (3-bin encoder): held-out-neuron R^2 per region, comm vs no-comm models;
       KL (nats) of each region's initial state, comm vs no-comm models (leak: no-comm should need more).
Row B  encoder window (3 / 10 / whole trial): 'need for communication' in target regions measured two ways
         ablation = R^2 lost when all channels are zeroed at test (comm-trained model)
         training gap = R^2(comm-trained) - R^2(trained without comm)
       and target-region KL for no-comm models (does the initial state absorb what communication carried?)
Row C/D  beta and training-set size: target-region R^2 and ablation reliance.
Targets = regions that receive communication in the ground truth (motor; B and C).
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

TGT = {"evmotor": [1], "mrnn_comm": [1, 2], "mrnn_nocomm": [1, 2], "mrnn_common": [1, 2]}
FULL = {"evmotor": 30, "mrnn_comm": 60}
NAMES = {"evmotor": ["evid.", "motor"], "mrnn_comm": list("ABC"), "mrnn_nocomm": list("ABC"), "mrnn_common": list("ABC")}
TITLE = {"evmotor": "evidence→motor", "mrnn_comm": "RNN A→B→C", "mrnn_nocomm": "RNN no links", "mrnn_common": "RNN hidden common drive"}
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#777777"


def runs(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RUNS, pattern, "metrics.json")))]


def r2t(m, data, key="all"):
    return float(np.mean([m["r2_clean"][str(r)][key] for r in TGT[data]]))


def abl(m, data):
    return float(np.mean([m["r2_clean"][str(r)]["all"] - m["ablate"]["all"][str(r)] for r in TGT[data]]))


def klt(m, data):
    return float(np.mean([m["kl_nats"][str(r)] for r in TGT[data]])) if "kl_nats" in m else np.nan


def mean_sd(v):
    v = [x for x in v if np.isfinite(x)]
    return (np.mean(v), np.std(v)) if v else (np.nan, np.nan)


def pattern(data, kind, k=3, nc=False):
    """kind vi / det; k encoder window."""
    sfx = "_nocomm" if nc else ""
    if k == 3:
        return f"step1_{data}_A_vi{sfx}_s*" if kind == "vi" else f"step1_{data}_B_w3_det{sfx}_s*"
    return f"step1_{data}_B_w{k}_{kind}{sfx}_s*"


fig = plt.figure(figsize=(19, 15))
gs = fig.add_gridspec(4, 4, hspace=0.6, wspace=0.32)

# ---------------- row A
for c, data in enumerate(["evmotor", "mrnn_comm", "mrnn_nocomm", "mrnn_common"]):
    a = fig.add_subplot(gs[0, c])
    R = len(NAMES[data])
    variants = [("VI", f"step1_{data}_A_vi_s*", BLUE, True), ("VI, no comm", f"step1_{data}_A_vi_nocomm_s*", BLUE, False),
                ("deterministic (step 0)", f"step0b_{data}_latent_s*", GREY, True),
                ("det., no comm", f"step0b_{data}_latent_nocomm_s*", GREY, False)]
    for k, (lab, pat, col, filled) in enumerate(variants):
        rr = runs(pat)
        for r in range(R):
            v = [m["r2_clean"][str(r)]["held_out"] for m in rr]
            if not v:
                continue
            x = r + (k - 1.5) * 0.2
            a.bar(x, np.mean(v), 0.18, color=col if filled else "white", edgecolor=col, lw=1.5, label=lab if r == 0 else None)
            a.scatter([x] * len(v), v, s=8, color="#222", zorder=3)
    a.set_xticks(range(R)); a.set_xticklabels(NAMES[data]); a.set_ylim(-0.2, 1.02); a.axhline(0, color="#aaa", lw=.8)
    a.set_title(f"A · {TITLE[data]}", fontsize=10)
    if c == 0:
        a.set_ylabel("test R² vs GT (held-out neurons)"); a.legend(fontsize=7, loc="lower left")
    # KL inset text: target-region KL comm vs nocomm
    kc = mean_sd([klt(m, data) for m in runs(f"step1_{data}_A_vi_s*")])[0]
    kn = mean_sd([klt(m, data) for m in runs(f"step1_{data}_A_vi_nocomm_s*")])[0]
    a.text(0.98, 0.04, f"target KL (nats)\ncomm {kc:.1f} | no comm {kn:.1f}", transform=a.transAxes, ha="right",
           va="bottom", fontsize=8, bbox=dict(fc="white", ec="#ccc"))

# ---------------- row B
for c, data in enumerate(["evmotor", "mrnn_comm"]):
    ks = [3, 10, FULL[data]]
    xl = ["3", "10", f"all {FULL[data]}"]
    a1, a2 = fig.add_subplot(gs[1, 2 * c]), fig.add_subplot(gs[1, 2 * c + 1])
    for kind, col in [("vi", BLUE), ("det", GREY)]:
        ab, gap, kl = [], [], []
        for k in ks:
            mc, mn = runs(pattern(data, kind, k)), runs(pattern(data, kind, k, True))
            ab.append(mean_sd([abl(m, data) for m in mc]))
            g_c, g_n = mean_sd([r2t(m, data) for m in mc])[0], mean_sd([r2t(m, data) for m in mn])[0]
            gap.append(g_c - g_n)
            kl.append(mean_sd([klt(m, data) for m in mn])[0] - mean_sd([klt(m, data) for m in mc])[0])
        ab = np.array(ab)
        lab = "VI" if kind == "vi" else "deterministic"
        a1.errorbar(range(3), ab[:, 0], ab[:, 1], color=col, marker="o", lw=2, capsize=3, label=f"{lab}: ablation drop")
        a1.plot(range(3), gap, color=col, marker="s", lw=2, ls="--", label=f"{lab}: comm − no-comm training gap")
        if kind == "vi":
            a2.plot(range(3), kl, color=col, marker="o", lw=2)
    a1.set_xticks(range(3)); a1.set_xticklabels(xl); a1.set_xlabel("encoder window (bins)")
    a1.axhline(0, color="#aaa", lw=.8)
    a1.set_ylabel("target R² attributable\nto communication"); a1.set_title(f"B · {TITLE[data]}: need for communication", fontsize=10)
    a1.legend(fontsize=7)
    a2.set_xticks(range(3)); a2.set_xticklabels(xl); a2.set_xlabel("encoder window (bins)"); a2.axhline(0, color="#aaa", lw=.8)
    a2.set_ylabel("extra target KL (nats)\nno-comm − comm model")
    a2.set_title(f"B · {TITLE[data]}: info the initial state\nabsorbs when comm is removed (VI)", fontsize=10)

# ---------------- row C (beta) and D (n_train)
for c, data in enumerate(["evmotor", "mrnn_comm"]):
    a = fig.add_subplot(gs[2, 2 * c])
    bs = [0.3, 1.0, 3.0]
    pats = [f"step1_{data}_C_beta0.3_s*", f"step1_{data}_A_vi_s*", f"step1_{data}_C_beta3.0_s*"]
    r2s = [mean_sd([r2t(m, data) for m in runs(p)]) for p in pats]
    abs_ = [mean_sd([abl(m, data) for m in runs(p)]) for p in pats]
    kls = [mean_sd([klt(m, data) for m in runs(p)])[0] for p in pats]
    a.errorbar(range(3), [x[0] for x in r2s], [x[1] for x in r2s], color=BLUE, marker="o", lw=2, capsize=3, label="target R²")
    a.errorbar(range(3), [x[0] for x in abs_], [x[1] for x in abs_], color=ORANGE, marker="o", lw=2, capsize=3, label="ablation drop")
    for i, k in enumerate(kls):
        a.annotate(f"KL {k:.1f}", (i, r2s[i][0]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    a.set_xticks(range(3)); a.set_xticklabels([str(b) for b in bs]); a.set_xlabel("β (KL weight)")
    a.set_ylim(0, 1.1); a.set_title(f"C · {TITLE[data]}: KL weight", fontsize=10); a.legend(fontsize=7)
    a = fig.add_subplot(gs[2, 2 * c + 1])
    ns = [100, 200, 500, 1005]
    for kind, col in [("vi", BLUE), ("det", GREY)]:
        pats = [f"step1_{data}_D_n{n}_{kind}_s*" for n in ns[:3]] + [pattern(data, kind, 3)]
        r2s = np.array([mean_sd([r2t(m, data) for m in runs(p)]) for p in pats])
        abs_ = np.array([mean_sd([abl(m, data) for m in runs(p)]) for p in pats])
        lab = "VI" if kind == "vi" else "det."
        a.errorbar(range(4), r2s[:, 0], r2s[:, 1], color=col, marker="o", lw=2, capsize=3, label=f"{lab}: target R²")
        a.errorbar(range(4), abs_[:, 0], abs_[:, 1], color=col, marker="s", lw=2, ls="--", capsize=3, label=f"{lab}: ablation drop")
    a.set_xticks(range(4)); a.set_xticklabels([str(n) for n in ns]); a.set_xlabel("training trials")
    a.set_ylim(-0.1, 1.1); a.set_title(f"D · {TITLE[data]}: data size", fontsize=10); a.legend(fontsize=7)

# ---------------- row: calibration (VI, A)
for c, data in enumerate(["evmotor", "mrnn_comm", "mrnn_nocomm", "mrnn_common"]):
    a = fig.add_subplot(gs[3, c])
    rr = runs(f"step1_{data}_A_vi_s*")
    R = len(NAMES[data])
    for r in range(R):
        sd = [m["calib"][str(r)]["mean_post_sd"] for m in rr if "calib" in m]
        er = [m["calib"][str(r)]["mean_abs_err"] for m in rr if "calib" in m]
        cr = [m["calib"][str(r)]["corr_sd_err"] for m in rr if "calib" in m]
        if not sd:
            continue
        a.bar(r - 0.2, np.mean(sd), 0.38, color=BLUE, label="posterior SD of prediction" if r == 0 else None)
        a.bar(r + 0.2, np.mean(er), 0.38, color=ORANGE, label="|error| vs GT" if r == 0 else None)
        a.text(r, max(np.mean(sd), np.mean(er)) * 1.03, f"r={np.mean(cr):.2f}", ha="center", fontsize=8)
    a.set_xticks(range(R)); a.set_xticklabels(NAMES[data])
    a.set_title(f"calibration · {TITLE[data]} (VI)", fontsize=10)
    if c == 0:
        a.legend(fontsize=7); a.set_ylabel("mean per entry\n(r = corr of SD with |error|)")

fig.suptitle("Step 1: variational initial states (encoder = first few bins + KL). Held-out test trials; dots/bars = seeds",
             fontsize=13)
out = os.path.join(RUNS, "step1_summary.png")
fig.savefig(out, dpi=100, bbox_inches="tight")
print(out)
