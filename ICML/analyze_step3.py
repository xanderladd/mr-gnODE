"""Step-3 (inferred inputs) figure.

A  known task inputs WITHHELD, inputs inferred (MR-LFADS setting), message ladder L0-L4 + a no-comm model:
   row 1 fit (target-region R^2; grey tick = same rung in step 2 with the TRUE inputs given, dashed = no-comm + inputs)
   row 2 reliance on communication (R^2 lost when all channels are zeroed)
   row 3 inferred-input recovery: own true input (regions that get one), hidden common drive (mrnn_common), and the
         leak check: target regions' inferred inputs decoding the SOURCE region's input (should be ~0)
B  beta_u sweep (L1): comm - no-comm fit gap and inferred-input info, per dataset
C  known inputs GIVEN + inferred inputs (L1): fit, reliance, drive recovery
D  causal vs bidirectional input encoder (L1): comm - no-comm gap
row 5  silencing gain (perturb_eval.py) on mrnn_comm / mrnn_chain: silence A -> C and silence B -> C
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

DATA = ["evmotor", "mrnn_comm", "mrnn_chain", "mrnn_nocomm", "mrnn_common"]
TGT = {"evmotor": [1], "mrnn_comm": [1, 2], "mrnn_chain": [1, 2], "mrnn_nocomm": [1, 2], "mrnn_common": [1, 2]}
SRC_INPUT = {"evmotor": 0, "mrnn_comm": 0, "mrnn_chain": 0}            # region whose input is communicated onward
TITLE = {"evmotor": "evidence→motor", "mrnn_comm": "RNN A→B→C (B→C ≈ A)", "mrnn_chain": "RNN A→B→C, B own input",
         "mrnn_nocomm": "RNN no links", "mrnn_common": "RNN hidden common drive"}
RUNGS = ["L0_gated", "L1_lin", "L2_rate", "L3_phi", "L4_phik"]
RLAB = ["L0 gated", "L1 lin(h)", "L2 lin(rate)", "L3 φ(h)", "L4 K∗φ(h)"]
BLUE, ORANGE, GREY, GREEN, PURPLE = "#257de0", "#f47230", "#777777", "#2a9d5c", "#8a5cd0"


def runs(pattern, fname="metrics.json"):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RUNS, pattern, fname)))]


def r2t(m, data):
    return float(np.mean([m["r2_clean"][str(r)]["all"] for r in TGT[data]]))


def abl(m, data):
    if not m["ablate"]:
        return np.nan
    return float(np.mean([m["r2_clean"][str(r)]["all"] - m["ablate"]["all"][str(r)] for r in TGT[data]]))


def mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def dots(a, x, v, col, w=0.6, filled=True):
    v = [x_ for x_ in v if np.isfinite(x_)]
    if not v:
        return
    a.bar(x, np.mean(v), w, color=col if filled else "white", edgecolor=col, lw=1.5)
    a.scatter(np.full(len(v), x), v, s=9, color="#222", zorder=3)


fig = plt.figure(figsize=(24, 24))
gs = fig.add_gridspec(5, 5, hspace=0.8, wspace=0.32)
X = np.arange(len(RUNGS))

for c, data in enumerate(DATA):
    a = fig.add_subplot(gs[0, c])
    for i, rg in enumerate(RUNGS):
        dots(a, i, [r2t(m, data) for m in runs(f"step3_{data}_A_{rg}_s*")], BLUE)
        ref = [r2t(m, data) for m in runs(f"step2_{data}_{rg}_s*")]
        if ref:
            a.plot([i - 0.35, i + 0.35], [np.mean(ref)] * 2, color=GREY, lw=2.5,
                   label="step 2, true inputs given" if i == 0 else None)
    nc = [r2t(m, data) for m in runs(f"step3_{data}_A_nocomm_s*")]
    if nc:
        a.axhline(np.mean(nc), color=ORANGE, ls="--", lw=1.5, label="no comm + inferred inputs")
    a.set_xticks(X); a.set_xticklabels(RLAB, fontsize=7, rotation=30, ha="right"); a.axhline(0, color="#aaa", lw=.8)
    a.set_ylim(min(-0.05, a.get_ylim()[0]), 1.02)
    a.set_title(f"A fit · {TITLE[data]}\n(task inputs withheld, inputs inferred)", fontsize=10)
    a.legend(fontsize=6, loc="lower left")
    if c == 0:
        a.set_ylabel("target-region test R² vs GT")

    a = fig.add_subplot(gs[1, c])
    for i, rg in enumerate(RUNGS):
        dots(a, i, [abl(m, data) for m in runs(f"step3_{data}_A_{rg}_s*")], ORANGE)
        ref = [abl(m, data) for m in runs(f"step2_{data}_{rg}_s*")]
        if ref:
            a.plot([i - 0.35, i + 0.35], [np.mean(ref)] * 2, color=GREY, lw=2.5)
    a.set_xticks(X); a.set_xticklabels(RLAB, fontsize=7, rotation=30, ha="right"); a.axhline(0, color="#aaa", lw=.8)
    a.set_title(f"A reliance · {TITLE[data]}\n(grey = step 2 with true inputs)", fontsize=10)
    if c == 0:
        a.set_ylabel("target R² lost, all channels zeroed")

    # row 3: input recovery
    a = fig.add_subplot(gs[2, c])
    rr = [m for m in runs(f"step3_{data}_A_L*_s*") if "u_recovery" in m]
    rn = [m for m in runs(f"step3_{data}_A_nocomm_s*") if "u_recovery" in m]
    labs, vals, cols = [], [], []
    R = len(rr[0]["u_recovery"]) if rr else 0
    for r in range(R):
        v = [m["u_recovery"][str(r)].get("own_input") for m in rr]
        if any(x is not None for x in v):
            labs.append(f"r{r} own input"); vals.append(v); cols.append(GREEN)
        v = [m["u_recovery"][str(r)].get("common_drive") for m in rr]
        if any(x is not None for x in v):
            labs.append(f"r{r} hidden drive"); vals.append(v); cols.append(PURPLE)
    if data in SRC_INPUT:
        s_ = SRC_INPUT[data]
        for r in TGT[data]:
            v = [m["u_recovery"][str(r)].get(f"input_of_{s_}") for m in rr]
            labs.append(f"r{r} ← src input\n(comm models)"); vals.append(v); cols.append(ORANGE)
            v = [m["u_recovery"][str(r)].get(f"input_of_{s_}") for m in rn]
            labs.append(f"r{r} ← src input\n(no-comm model)"); vals.append(v); cols.append(GREY)
    for i, (v, col) in enumerate(zip(vals, cols)):
        dots(a, i, [x for x in v if x is not None], col)
    a.set_xticks(range(len(labs))); a.set_xticklabels(labs, fontsize=7, rotation=30, ha="right")
    a.set_ylim(-0.1, 1.02); a.axhline(0, color="#aaa", lw=.8)
    a.set_title(f"A inferred-input content · {TITLE[data]}\n(all comm rungs pooled; CV ridge R²)", fontsize=10)
    if c == 0:
        a.set_ylabel("R² of true signal from\nregion's inferred input")

# ---------------- row 4: B beta_u sweep, C known+inferred, D bidir
a = fig.add_subplot(gs[3, 0:2])
bus = ["0.1", "1", "10"]
for k, data in enumerate(["evmotor", "mrnn_chain", "mrnn_common"]):
    gap, klu = [], []
    for bu in bus:
        if bu == "1":
            mc, mn = runs(f"step3_{data}_A_L1_lin_s*"), runs(f"step3_{data}_A_nocomm_s*")
        else:
            mc, mn = runs(f"step3_{data}_B_bu{bu}_s*"), runs(f"step3_{data}_B_bu{bu}_nocomm_s*")
        gap.append(mean([r2t(m, data) for m in mc]) - mean([r2t(m, data) for m in mn]))
        klu.append(mean([np.mean([v for r, v in m["u_nats_per_bin"].items() if int(r) in TGT[data]]) for m in mn]))
    col = [GREEN, BLUE, PURPLE][k]
    a.plot(range(3), gap, marker="o", lw=2, color=col, label=f"{TITLE[data]}: R² gap comm − no-comm")
    for i, kv in enumerate(klu):
        a.annotate(f"{kv:.2f}", (i, gap[i]), textcoords="offset points", xytext=(6, 4), fontsize=7, color=col)
a.set_xticks(range(3)); a.set_xticklabels([f"β_u={b}" for b in bus]); a.axhline(0, color="#aaa", lw=.8)
a.set_ylabel("target R²(comm) − R²(no comm)")
a.set_title("B · KL weight on inferred inputs: does a no-comm model catch up?\n"
            "(numbers = no-comm model's target-region input info, nats/bin)", fontsize=10)
a.legend(fontsize=7)

a = fig.add_subplot(gs[3, 2:4])
for i, data in enumerate(DATA):
    mc, mn = runs(f"step3_{data}_C_known_s*"), runs(f"step3_{data}_C_known_nocomm_s*")
    ref = runs(f"step2_{data}_L1_lin_s*")
    a.bar(i - 0.27, mean([r2t(m, data) for m in mc]), 0.26, color=BLUE, label="comm + known + inferred" if i == 0 else None)
    a.bar(i, mean([r2t(m, data) for m in mn]), 0.26, color=ORANGE, label="no comm + known + inferred" if i == 0 else None)
    a.bar(i + 0.27, mean([r2t(m, data) for m in ref]), 0.26, color=GREY, label="step 2 (known only)" if i == 0 else None)
    a.text(i - 0.27, 0.02, f"abl\n{mean([abl(m, data) for m in mc]):.2f}", ha="center", fontsize=7, color="white")
    if data == "mrnn_common":
        dr = mean([mean([m["u_recovery"][str(r)].get("common_drive") for r in range(3)]) for m in mc])
        a.text(i, 1.0, f"drive R² {dr:.2f}", ha="center", fontsize=8)
a.set_xticks(range(len(DATA))); a.set_xticklabels([TITLE[d] for d in DATA], fontsize=7, rotation=15)
a.set_ylim(0, 1.08); a.set_ylabel("target-region R²")
a.set_title("C · known inputs given AND inputs inferred (L1); 'abl' = R² lost when comm zeroed", fontsize=10)
a.legend(fontsize=7, loc="upper right")

a = fig.add_subplot(gs[3, 4])
for i, data in enumerate(["evmotor", "mrnn_chain"]):
    for j, (lab, pc, pn) in enumerate([("causal", f"step3_{data}_A_L1_lin_s*", f"step3_{data}_A_nocomm_s*"),
                                       ("bidir", f"step3_{data}_D_bidir_s*", f"step3_{data}_D_bidir_nocomm_s*")]):
        g = mean([r2t(m, data) for m in runs(pc)]) - mean([r2t(m, data) for m in runs(pn)])
        a.bar(i + (j - 0.5) * 0.38, g, 0.36, color=[BLUE, ORANGE][j], label=lab if i == 0 else None)
a.set_xticks([0, 1]); a.set_xticklabels(["evidence→motor", "RNN chain"], fontsize=8); a.axhline(0, color="#aaa", lw=.8)
a.set_title("D · input encoder: R² gap comm − no-comm\n(acausal encoder sees the future)", fontsize=10)
a.legend(fontsize=7)


# ---------------- row 5: silencing gain
def gains(pattern, key):
    return [json.load(open(f))[key]["gain"] for f in sorted(glob.glob(os.path.join(RUNS, pattern, "perturb.json")))]


PL = [("step2", "L1_lin", "step 2 L1\n(true inputs)")] + [("step3", f"A_{r}", f"{t}\n(inferred)") for r, t in zip(RUNGS, RLAB)] + \
     [("step3", "C_known", "L1 known+\ninferred")]
for c, data in enumerate(["mrnn_comm", "mrnn_chain"]):
    for j, (key, ttl) in enumerate([("silence0->r2", "silence A → C"), ("silence1->r2", "silence B → C")]):
        a = fig.add_subplot(gs[4, 2 * c + j])
        for i, (tag, lab, txt) in enumerate(PL):
            dots(a, i, gains(f"{tag}_{data}_{lab}_s*", key), GREY if tag == "step2" else BLUE, w=0.7)
        a.axhline(1, color="#222", ls="--", lw=1); a.axhline(0, color="#aaa", lw=.8)
        a.set_xticks(range(len(PL))); a.set_xticklabels([p[2] for p in PL], fontsize=6, rotation=40, ha="right")
        a.set_ylim(-0.15, 1.15)
        a.set_title(f"silencing · {TITLE[data]}\n{ttl} (gain; 1 = correct size)", fontsize=10)
        if c == 0 and j == 0:
            a.set_ylabel("slope of predicted on true Δrate")

fig.suptitle("Step 3: inferred inputs (VI; causal input encoder, 4 dims/region, learned Gaussian prior). "
             "Held-out test trials; dots = seeds", fontsize=13, y=0.92)
out = os.path.join(RUNS, "step3_summary.png")
fig.savefig(out, dpi=90, bbox_inches="tight")
print(out)
