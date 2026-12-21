"""Figure for the Chen QC: population PSTH stim vs control per region, and per-session effect sizes."""
import json, glob, sys, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

QC = sys.argv[1] if len(sys.argv) > 1 else "D:/mr-gnODE/ICML/data/chen2024/qc"
REG = ["ALM", "Thalamus", "Striatum", "Midbrain", "Medulla"]
t = np.arange(-0.3, 0.8, 0.01) + 0.005
F = sorted(glob.glob(os.path.join(QC, "*.json")))
ps = collections.defaultdict(list); eff = collections.defaultdict(list)
for f in F:
    r = json.load(open(f))
    by = collections.defaultdict(list)
    for u in r["units"]:
        by[u["region"]].append(u)
    for k, v in r["psth"].items():
        if v["n"] < 20:
            continue
        s, c = np.array(v["stim"]), np.array(v["ctl"])
        base = c[t < 0].mean()
        ps[k].append((s / base, c / base))
        eff[k].append((np.median([u["rs2"] / max(u["rc2"], .5) for u in by[k]]), np.mean([u["p1"] < .01 for u in by[k]])))

fig, ax = plt.subplots(2, 5, figsize=(18, 7), gridspec_kw=dict(hspace=0.45, wspace=0.3))
for i, k in enumerate(REG):
    a = ax[0, i]
    S = np.array([x[0] for x in ps[k]]); C = np.array([x[1] for x in ps[k]])
    a.axvspan(0, 0.5, color="#cce3fd", lw=0); a.axvspan(0.02, 0.12, color="#84b9f3", lw=0, alpha=0.6)
    a.plot(t, C.mean(0), color="#555", lw=2, label="control")
    a.plot(t, S.mean(0), color="#257de0", lw=2, label="ALM photoinhibition")
    a.set_title(f"{k} ({len(S)} sessions)"); a.set_xlabel("s from stim onset")
    if i == 0:
        a.set_ylabel("population rate\n(÷ pre-onset control)"); a.legend(fontsize=8, loc="lower left")
    a = ax[1, i]
    e = np.array(eff[k])
    a.scatter(e[:, 0], e[:, 1], s=18, color="#257de0")
    a.axvline(1, color="#999", lw=0.8)
    a.set_xlim(0, 1.6); a.set_ylim(0, 1)
    a.set_xlabel("median rate ratio stim/ctl\n(20–470 ms)")
    if i == 0:
        a.set_ylabel("fraction of units changed\n20–120 ms (p<.01)")
fig.suptitle(f"Chen 2024 shortlist ({len(F)} sessions): ALM photoinhibition and downstream effects "
             "(paper-QC units; shaded = stim 0–0.5 s, dark = 20–120 ms test window)", fontsize=12)
out = os.path.join(os.path.dirname(QC), "chen_qc_summary.png")
fig.savefig(out, dpi=110, bbox_inches="tight"); print(out)
