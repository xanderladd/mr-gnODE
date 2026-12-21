"""Step-3b figure: AR(1) vs iid prior on the inferred inputs, beta_u sweep (L1 messages, known inputs withheld).

columns: evidence->motor, RNN chain, RNN hidden common drive
rows: 1 target-region fit (filled = comm, hollow = no-comm; grey line = step-2 L1 with the TRUE inputs given)
      2 fit of the input-receiving regions (the sources of communication)
      3 reliance on communication (R^2 lost when all channels are zeroed)
      4 inferred-input recovery (CV ridge R^2, u at lags -2..+4 bins): own true input; hidden drive (common)
      5 inferred-input information, nats/bin per region (comm models)
row 6: silencing gains on mrnn_chain (silence A -> C, silence B -> C)
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

DATA = ["evmotor", "mrnn_chain", "mrnn_common"]
TITLE = {"evmotor": "evidence→motor", "mrnn_chain": "RNN A→B→C, B own input", "mrnn_common": "RNN hidden common drive"}
TGT = {"evmotor": [1], "mrnn_chain": [1, 2], "mrnn_common": [1, 2]}
RECV = {"evmotor": [0], "mrnn_chain": [0, 1], "mrnn_common": [0, 1, 2]}   # regions that get their own true input
CONDS = ["step3b_{d}_iid_bu1", "step3c_{d}_iid_bu1_cd", "step3b_{d}_ar1_bu0.3", "step3b_{d}_ar1_bu1",
         "step3c_{d}_ar1_bu1_cd", "step3b_{d}_ar1_bu3", "step3b_{d}_ar1_bu1_bidir", "step3c_{d}_ar1_bu1_bidir_cd"]
CLAB = ["iid", "iid\n+CD", "AR1\nβ=0.3", "AR1", "AR1\n+CD", "AR1\nβ=3", "AR1\nbidir", "AR1 bidir\n+CD"]
BLUE, ORANGE, GREY, GREEN, PURPLE = "#257de0", "#f47230", "#777777", "#2a9d5c", "#8a5cd0"


def runs(pattern, fname="metrics.json"):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RUNS, pattern, fname)))]


def fit(m, regs):
    return float(np.mean([m["r2_clean"][str(r)]["all"] for r in regs]))


def abl(m, regs):
    return float(np.mean([m["r2_clean"][str(r)]["all"] - m["ablate"]["all"][str(r)] for r in regs]))


def dots(a, x, v, col, w=0.38, filled=True):
    v = [x_ for x_ in v if x_ is not None and np.isfinite(x_)]
    if not v:
        return
    a.bar(x, np.mean(v), w, color=col if filled else "white", edgecolor=col, lw=1.5)
    a.scatter(np.full(len(v), x), v, s=9, color="#222", zorder=3)


fig = plt.figure(figsize=(21, 26))
gs = fig.add_gridspec(6, 3, hspace=0.75, wspace=0.28)
X = np.arange(len(CONDS))

for c, data in enumerate(DATA):
    conds = [k.format(d=data) for k in CONDS if runs(k.format(d=data) + "_s*")]
    xs = np.arange(len(conds)); labs = [CLAB[[c.format(d=data) for c in CONDS].index(k)] for k in conds]
    ref = runs(f"step2_{data}_L1_lin_s*")
    # rows 1-2: fit (target; input-receiving regions)
    for row, regs, ttl in [(0, TGT[data], "target-region fit"), (1, RECV[data], "fit of input-receiving regions")]:
        a = fig.add_subplot(gs[row, c])
        for i, k in enumerate(conds):
            dots(a, i - 0.2, [fit(m, regs) for m in runs(f"{k}_s*")], BLUE)
            dots(a, i + 0.2, [fit(m, regs) for m in runs(f"{k}_nocomm_s*")], ORANGE, filled=False)
        if ref:
            a.axhline(np.mean([fit(m, regs) for m in ref]), color=GREY, lw=2, label="step 2 L1, true inputs given")
        a.bar([], [], color=BLUE, label="comm"); a.bar([], [], color="white", edgecolor=ORANGE, label="no comm")
        a.set_xticks(xs); a.set_xticklabels(labs, fontsize=8); a.axhline(0, color="#aaa", lw=.8)
        a.set_ylim(min(-0.05, a.get_ylim()[0]), 1.02)
        a.set_title(f"{ttl} · {TITLE[data]}\n(task inputs withheld, inputs inferred)", fontsize=10)
        a.legend(fontsize=7, loc="lower left")
        if c == 0:
            a.set_ylabel("test R² vs GT rates")
    # row 3: reliance
    a = fig.add_subplot(gs[2, c])
    for i, k in enumerate(conds):
        dots(a, i, [abl(m, TGT[data]) for m in runs(f"{k}_s*")], ORANGE, w=0.6)
    if ref:
        a.axhline(np.mean([abl(m, TGT[data]) for m in ref]), color=GREY, lw=2, label="step 2 L1, true inputs given")
        a.legend(fontsize=7)
    a.set_xticks(xs); a.set_xticklabels(labs, fontsize=8); a.axhline(0, color="#aaa", lw=.8)
    a.set_title(f"reliance on comm · {TITLE[data]}", fontsize=10)
    if c == 0:
        a.set_ylabel("target R² lost, all channels zeroed")
    # row 4: recovery
    a = fig.add_subplot(gs[3, c])
    keys = [("own_input_lag", GREEN, "own true input")] + ([("common_drive_lag", PURPLE, "hidden drive")] if data == "mrnn_common" else [])
    w = 0.8 / len(keys)
    for j, (key, col, lab) in enumerate(keys):
        for i, k in enumerate(conds):
            v = [np.mean([m["u_recovery"][str(r)][key] for r in RECV[data]]) for m in runs(f"{k}_s*")]
            dots(a, i + (j - (len(keys) - 1) / 2) * w, v, col, w=w * 0.9)
        a.bar([], [], color=col, label=lab)
    a.set_xticks(xs); a.set_xticklabels(labs, fontsize=8); a.set_ylim(0, 1); a.legend(fontsize=7)
    a.set_title(f"inferred-input recovery · {TITLE[data]}\n(comm models; CV ridge R², u at lags −2..+4 bins)", fontsize=10)
    if c == 0:
        a.set_ylabel("R² of true signal")
    # row 5: nats/bin
    a = fig.add_subplot(gs[4, c])
    R = len(runs(f"{conds[0]}_s*")[0]["u_nats_per_bin"])
    w = 0.8 / R
    for r in range(R):
        for i, k in enumerate(conds):
            dots(a, i + (r - (R - 1) / 2) * w, [m["u_nats_per_bin"][str(r)] for m in runs(f"{k}_s*")],
                 [BLUE, GREEN, PURPLE][r], w=w * 0.9)
        a.bar([], [], color=[BLUE, GREEN, PURPLE][r], label=f"region {'ABC'[r]}{' (input)' if r in RECV[data] else ''}")
    a.set_yscale("log"); a.set_xticks(xs); a.set_xticklabels(labs, fontsize=8); a.legend(fontsize=7)
    a.set_title(f"inferred-input information · {TITLE[data]}", fontsize=10)
    if c == 0:
        a.set_ylabel("nats / bin (KL)")

# row 6: silencing on chain
def gains(pattern, key):
    return [json.load(open(f))[key]["gain"] for f in sorted(glob.glob(os.path.join(RUNS, pattern, "perturb.json")))]

for j, (key, ttl) in enumerate([("silence0->r2", "silence A → C"), ("silence1->r2", "silence B → C")]):
    a = fig.add_subplot(gs[5, j])
    labs = ["step 2 L1\n(true inputs)", "step 3 L1\niid β=1 (v1)"] + CLAB
    pats = ["step2_mrnn_chain_L1_lin_s*", "step3_mrnn_chain_A_L1_lin_s*"] + [k.format(d="mrnn_chain") + "_s*" for k in CONDS]
    for i, p in enumerate(pats):
        dots(a, i, gains(p, key), GREY if i == 0 else BLUE, w=0.6)
    a.axhline(1, color="#222", ls="--", lw=.8); a.axhline(0, color="#aaa", lw=.8)
    a.set_xticks(range(len(pats))); a.set_xticklabels(labs, fontsize=7)
    a.set_title(f"silencing · {TITLE['mrnn_chain']}\n{ttl} (gain; 1 = correct size)", fontsize=10)
    if j == 0:
        a.set_ylabel("slope of predicted on true Δrate")

fig.suptitle("Step 3b/c: AR(1) vs iid input prior, β_u, coordinated dropout (CD 0.3); L1 messages, known inputs withheld; dots = seeds",
             fontsize=13, y=0.9)
out = os.path.join(RUNS, "step3b_summary.png")
fig.savefig(out, dpi=80, bbox_inches="tight")
print(out)
