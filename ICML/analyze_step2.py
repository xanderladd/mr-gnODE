"""Step-2 (message form ladder) figure.

Row 1  fit: target-region test R^2 vs GT per rung (seeds as dots); dashed = model trained without communication
Row 2  reliance: R^2 lost in target regions when ALL channels are zeroed at test (nocomm dataset: should be ~0)
Row 3  attribution on C (chain datasets) / motor (evmotor):
         ablation drop of the TRUE channel vs the SPURIOUS one (A->C), and
         recovery of the GT message (CV ridge R^2) from the true channel's effect vs the spurious channel's
Row 4  information-bottleneck rung: message info (nats/bin) per channel, and the lambda sweep
Row 5  in-silico silencing vs GT silencing (perturb_eval.py): gain (slope of predicted on true rate change) in C
       after silencing A or B; rungs trained on observational data only, and L0/L1 trained with 25% perturbation
       trials (step2b: A silenced / B silenced)
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

DATA = ["evmotor", "mrnn_comm", "mrnn_chain", "mrnn_nocomm"]
TGT = {"evmotor": [1], "mrnn_comm": [1, 2], "mrnn_chain": [1, 2], "mrnn_nocomm": [1, 2]}
TITLE = {"evmotor": "evidence→motor", "mrnn_comm": "RNN A→B→C (B→C ≈ A)",
         "mrnn_chain": "RNN A→B→C, B has own input", "mrnn_nocomm": "RNN no links (null)"}
RUNGS = ["L0_gated", "L1_lin", "L2_rate", "L3_phi", "L4_phik", "L5_phik_ib1"]
RLAB = ["L0 gated\n(workshop)", "L1 lin(h)", "L2 lin(rate)", "L3 φ(h)", "L4 K∗φ(h)", "L5 K∗φ + IB"]
NOCOMM = {"evmotor": "step1_evmotor_A_vi_nocomm_s*", "mrnn_comm": "step1_mrnn_comm_A_vi_nocomm_s*",
          "mrnn_chain": "step2_mrnn_chain_nocomm_s*", "mrnn_nocomm": "step1_mrnn_nocomm_A_vi_nocomm_s*"}
BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#777777", "#2a9d5c"


def runs(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RUNS, pattern, "metrics.json")))]


def r2t(m, data):
    return float(np.mean([m["r2_clean"][str(r)]["all"] for r in TGT[data]]))


def abl(m, data, key="all", regs=None):
    regs = regs or TGT[data]
    return float(np.mean([m["r2_clean"][str(r)]["all"] - m["ablate"][key][str(r)] for r in regs]))


def dots(a, x, v, col, filled=True, w=0.6):
    if not v:
        return
    a.bar(x, np.mean(v), w, color=col if filled else "white", edgecolor=col, lw=1.5)
    a.scatter(np.full(len(v), x), v, s=9, color="#222", zorder=3)


fig = plt.figure(figsize=(20, 22))
gs = fig.add_gridspec(5, 4, hspace=0.75, wspace=0.3)
X = np.arange(len(RUNGS))

for c, data in enumerate(DATA):
    a = fig.add_subplot(gs[0, c])
    for i, rg in enumerate(RUNGS):
        dots(a, i, [r2t(m, data) for m in runs(f"step2_{data}_{rg}_s*")], BLUE)
    nc = [r2t(m, data) for m in runs(NOCOMM[data])]
    if nc:
        a.axhline(np.mean(nc), color=GREY, ls="--", lw=1.5, label="trained without comm")
        a.legend(fontsize=7, loc="lower right")
    a.set_xticks(X); a.set_xticklabels(RLAB, fontsize=7); a.set_ylim(min(-0.05, a.get_ylim()[0]), 1.02)
    a.axhline(0, color="#aaa", lw=.8)
    a.set_title(f"fit · {TITLE[data]}", fontsize=10)
    if c == 0:
        a.set_ylabel("target-region test R² vs GT")

    a = fig.add_subplot(gs[1, c])
    for i, rg in enumerate(RUNGS):
        dots(a, i, [abl(m, data) for m in runs(f"step2_{data}_{rg}_s*")], ORANGE)
    a.set_xticks(X); a.set_xticklabels(RLAB, fontsize=7); a.axhline(0, color="#aaa", lw=.8)
    a.set_title(f"reliance · {TITLE[data]}", fontsize=10)
    if c == 0:
        a.set_ylabel("target R² lost when all\nchannels zeroed at test")

# ---------------- row 3: attribution
ATTR = [("evmotor", "0->1", None, 1), ("mrnn_comm", "1->2", "0->2", 2), ("mrnn_chain", "1->2", "0->2", 2)]
for c, (data, true, spur, reg) in enumerate(ATTR):
    a = fig.add_subplot(gs[2, c])
    for i, rg in enumerate(RUNGS):
        rr = runs(f"step2_{data}_{rg}_s*")
        if not rr:
            continue
        dt = [abl(m, data, true, [reg]) for m in rr]
        a.bar(i - 0.2, np.mean(dt), 0.38, color=BLUE, label="ablate TRUE channel" if i == 0 else None)
        a.scatter(np.full(len(dt), i - 0.2), dt, s=8, color="#222", zorder=3)
        if spur:
            ds = [abl(m, data, spur, [reg]) for m in rr]
            a.bar(i + 0.2, np.mean(ds), 0.38, color=ORANGE, label="ablate SPURIOUS A→C" if i == 0 else None)
            a.scatter(np.full(len(ds), i + 0.2), ds, s=8, color="#222", zorder=3)
        da = [abl(m, data, "all", [reg]) for m in rr]
        a.plot([i - 0.4, i + 0.4], [np.mean(da)] * 2, color="#222", lw=1.5, label="ablate all" if i == 0 else None)
    a.set_xticks(X); a.set_xticklabels(RLAB, fontsize=7); a.axhline(0, color="#aaa", lw=.8)
    a.set_title(f"attribution · {TITLE[data]}\nR² lost in {'motor' if data == 'evmotor' else 'C'}", fontsize=10)
    a.legend(fontsize=7)
    if c == 0:
        a.set_ylabel("target R² lost")

a = fig.add_subplot(gs[2, 3])
for k, (data, true, spur, reg) in enumerate(ATTR):
    col = [GREEN, BLUE, ORANGE][k]
    for i, rg in enumerate(RUNGS):
        rr = [m for m in runs(f"step2_{data}_{rg}_s*") if "msg_recovery" in m]
        if not rr:
            continue
        a.scatter(i + (k - 1) * 0.22, np.mean([m["msg_recovery"][true][true] for m in rr]), color=col, s=40,
                  label=f"{TITLE[data]}: true ch." if i == 0 else None)
        if spur:
            a.scatter(i + (k - 1) * 0.22, np.mean([m["msg_recovery"][true][spur] for m in rr]), facecolor="white",
                      edgecolor=col, s=40, lw=1.5, label=f"{TITLE[data]}: spurious A→C" if i == 0 else None)
a.set_xticks(X); a.set_xticklabels(RLAB, fontsize=7); a.set_ylim(-0.05, 1.02)
a.set_title("GT message recovered from a channel's effect\n(CV ridge R², GT = into motor / into C)", fontsize=10)
a.legend(fontsize=6, loc="lower left")

# ---------------- row 4: IB
for c, data in enumerate(DATA):
    a = fig.add_subplot(gs[3, c])
    rr = [m for m in runs(f"step2_{data}_L5_phik_ib1_s*") if "msg_nats_per_bin" in m]
    if not rr:
        continue
    keys = list(rr[0]["msg_nats_per_bin"])
    gt = {"evmotor": ["0->1"], "mrnn_nocomm": []}.get(data, ["0->1", "1->2"])
    for i, k in enumerate(keys):
        dots(a, i, [m["msg_nats_per_bin"][k] for m in rr], GREEN if k in gt else GREY)
    a.set_xticks(range(len(keys))); a.set_xticklabels(keys, fontsize=8)
    a.set_title(f"IB (λ=1) · {TITLE[data]}\nmessage info per channel (green = true link)", fontsize=10)
    if c == 0:
        a.set_ylabel("nats / bin")
    if data in ("evmotor", "mrnn_chain"):
        lines = []
        for lam in ["0.1", "1", "10"]:
            q = runs(f"step2_{data}_L5_phik_ib{lam}_s*")
            if q:
                lines.append(f"λ={lam}: R² {np.mean([r2t(m, data) for m in q]):.2f}, "
                             f"Σnats {np.mean([sum(m['msg_nats_per_bin'].values()) for m in q]):.2f}")
        a.text(0.98, 0.97, "\n".join(lines), transform=a.transAxes, ha="right", va="top", fontsize=7,
               bbox=dict(fc="white", ec="#ccc"))


# ---------------- row 5: perturbation prediction
def pert(pattern, key):
    return [json.load(open(f))[key]["gain"] for f in sorted(glob.glob(os.path.join(RUNS, pattern, "perturb.json")))]


PLAB = RUNGS + ["L0_gated_pert0", "L1_lin_pert0", "L0_gated_pert1", "L1_lin_pert1"]
PTXT = RLAB + ["L0 +silA\ntrials", "L1 +silA\ntrials", "L0 +silB\ntrials", "L1 +silB\ntrials"]
for c, data in enumerate(["mrnn_comm", "mrnn_chain"]):
    for j, (key, ttl) in enumerate([("silence0->r2", "silence A → change in C"),
                                    ("silence1->r2", "silence B → change in C")]):
        a = fig.add_subplot(gs[4, 2 * c + j])
        for i, lab in enumerate(PLAB):
            tag = "step2b" if "pert" in lab else "step2"
            dots(a, i, pert(f"{tag}_{data}_{lab}_s*", key), GREEN if "pert" in lab else BLUE, w=0.7)
        a.axhline(1, color="#222", ls="--", lw=1); a.axhline(0, color="#aaa", lw=.8)
        a.set_xticks(range(len(PLAB))); a.set_xticklabels([t.replace("\n", " ") for t in PTXT], fontsize=7, rotation=55, ha="right")
        a.set_ylim(-0.15, 1.15)
        a.set_title(f"perturbation · {TITLE[data]}\n{ttl} (gain; 1 = correct size)", fontsize=10)
        if c == 0 and j == 0:
            a.set_ylabel("slope of predicted on true Δrate")

fig.suptitle("Step 2: message form ladder (all VI, 3-bin encoder; L1–L5 rank k=4). Held-out test trials; dots = seeds",
             fontsize=13, y=0.93)
out = os.path.join(RUNS, "step2_summary.png")
fig.savefig(out, dpi=100, bbox_inches="tight")
print(out)
