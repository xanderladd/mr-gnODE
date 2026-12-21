"""Step-0 figure: does removing the passthrough keep reconstruction good AND make communication necessary?

Row 1  test R^2 vs noise-free ground truth, per region (held-out trials), 4 model variants.
Row 2  communication reliance = R^2(full) - R^2(all channels zeroed at test), comm-trained models only.
Row 3  per-channel reliance for the latent model: R^2 drop of the TARGET region when one channel is zeroed.
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

TAG = sys.argv[1] if len(sys.argv) > 1 else "step0"
DATA = ["evmotor", "mrnn_comm", "mrnn_nocomm", "mrnn_common"]
TITLE = {"evmotor": "evidence → motor (LSTM)\nGT: 0→1 only",
         "mrnn_comm": "3-region RNN, Poisson\nGT: A→B→C",
         "mrnn_nocomm": "3-region RNN, Poisson\nGT: no links (null)",
         "mrnn_common": "3-region RNN, Poisson\nGT: no links + hidden shared drive"}
RNAME = {"evmotor": ["evidence", "motor"]}
VAR = [("latent", False, "fixed (latent)", "#257de0", True), ("latent", True, "fixed, no comm", "#257de0", False),
       ("legacy", False, "legacy passthrough", "#f47230", True), ("legacy", True, "legacy, no comm", "#f47230", False)]


def load(data, mode, nc):
    out = []
    for f in sorted(glob.glob(os.path.join(RUNS, f"{TAG}_{data}_{mode}{'_nocomm' if nc else ''}_s*", "metrics.json"))):
        out.append(json.load(open(f)))
    return out


fig, ax = plt.subplots(3, 4, figsize=(17, 11), gridspec_kw=dict(hspace=0.55, wspace=0.28))
summary = {}
for c, data in enumerate(DATA):
    runs = {(m, nc): load(data, m, nc) for m, nc, *_ in VAR}
    ref = next((v for v in runs.values() if v), None)
    if ref is None:
        continue
    R = len(ref[0]["r2_clean"])
    names = RNAME.get(data, ["A", "B", "C"][:R])
    # --- row 1: R^2
    a = ax[0, c]
    w = 0.2
    for k, (m, nc, lab, col, filled) in enumerate(VAR):
        for r in range(R):
            vals = [x["r2_clean"][str(r)]["held_out"] for x in runs[(m, nc)]]
            if not vals:
                continue
            xpos = r + (k - 1.5) * w
            a.bar(xpos, np.mean(vals), w * 0.9, color=col if filled else "white", edgecolor=col, lw=1.5,
                  label=lab if r == 0 else None)
            a.scatter([xpos] * len(vals), vals, s=10, color="#333", zorder=3)
            summary.setdefault(data, {}).setdefault(lab, {})[names[r]] = round(float(np.mean(vals)), 3)
    a.set_xticks(range(R)); a.set_xticklabels(names)
    a.set_ylim(-0.5, 1.02)  # bars below -0.5 are clipped (legacy Poisson copies spike noise); a.axhline(0, color="#999", lw=0.8)
    a.set_title(TITLE[data], fontsize=10)
    if c == 0:
        a.set_ylabel("test R² vs ground truth\n(held-out neurons)")
    # --- row 2: reliance on communication (all channels zeroed)
    a = ax[1, c]
    for k, (m, lab, col) in enumerate([("latent", "fixed (latent)", "#257de0"), ("legacy", "legacy passthrough", "#f47230")]):
        rr = runs[(m, False)]
        for r in range(R):
            drops = [x["r2_clean"][str(r)]["all"] - x["ablate"]["all"][str(r)] for x in rr]
            if not drops:
                continue
            xpos = r + (k - 0.5) * 0.35
            a.bar(xpos, np.mean(drops), 0.32, color=col, label=lab if r == 0 else None)
            a.scatter([xpos] * len(drops), drops, s=10, color="#333", zorder=3)
    a.set_xticks(range(R)); a.set_xticklabels(names); a.axhline(0, color="#999", lw=0.8)
    if c == 0:
        a.set_ylabel("R² lost when all\ncommunication is zeroed")
    # --- row 3: per-channel reliance, latent model (target-region drop)
    a = ax[2, c]
    rr = runs[("latent", False)]
    if rr:
        chans = [k for k in rr[0]["ablate"] if k != "all"]
        M = np.zeros((R, R))
        for ch in chans:
            s, t = map(int, ch.split("->"))
            M[s, t] = np.mean([x["r2_clean"][str(t)]["all"] - x["ablate"][ch][str(t)] for x in rr])
        np.fill_diagonal(M, np.nan)
        vmax = max(0.05, np.nanmax(np.abs(M)))
        im = a.imshow(M, cmap="Blues", vmin=0, vmax=vmax)
        for s in range(R):
            for t in range(R):
                if s != t:
                    a.text(t, s, f"{M[s, t]:.2f}", ha="center", va="center", fontsize=10,
                           color="white" if M[s, t] > 0.6 * vmax else "#222")
        a.set_xticks(range(R)); a.set_xticklabels(names); a.set_yticks(range(R)); a.set_yticklabels(names)
        a.set_xlabel("target region"); a.set_ylabel("source region")
        a.set_title("fixed model: target R² lost\nwhen one channel is zeroed", fontsize=9)
        plt.colorbar(im, ax=a, fraction=0.046)
ax[0, 0].legend(fontsize=8, loc="lower left")
ax[1, 0].legend(fontsize=8, loc="upper left")
fig.suptitle("Step 0: removing the passthrough (held-out test trials, 3 seeds; dots = seeds)", fontsize=13)
out = os.path.join(RUNS, f"{TAG}_summary.png")
fig.savefig(out, dpi=110, bbox_inches="tight")
json.dump(summary, open(os.path.join(RUNS, f"{TAG}_summary.json"), "w"), indent=1)
print(out)
print(json.dumps(summary, indent=1))
