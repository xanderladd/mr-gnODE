"""Step-4 phase diagrams: one price-conditioned fit per dataset, evaluated over (log10 beta_u, log10 beta_m).

columns: evidence->motor, RNN chain, RNN hidden common drive (comm model, mean over seeds)
rows: 1 message share of the information: msg nats / (msg + input nats)
      2 inferred-input information (nats/bin, all regions)     3 message information (nats/bin, all channels)
      4 target-region fit (GT)                                 5 effectome cosine with the GT graph (common: false-effect share)
      6 silencing gain (GT; mean over true links)              7 data-only model comparison: negative ELBO, no comm - comm
markers: where each data-only selection rule picks (comm model):
  o min co-smoothing NLL   s min unweighted -ELBO   ^ min forecast NLL   * GECO: min total nats with co-smoothing within
  2% of its range of the best
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

DATA = ["evmotor", "mrnn_chain", "mrnn_common"]
TAG = sys.argv[1] if len(sys.argv) > 1 else "step4"
TITLE = {"evmotor": "evidence→motor (A→B)", "mrnn_chain": "RNN A→B→C, B own input", "mrnn_common": "RNN hidden common drive (no links)"}
TGT = {"evmotor": [1], "mrnn_chain": [1, 2], "mrnn_common": [1, 2]}


def load(pattern):
    P = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RUNS, pattern, "phase.json")))]
    if not P:
        return None
    gu, gm = np.array(P[0]["lbu"]), np.array(P[0]["lbm"])
    n = len(gu)

    def field(fn):
        return np.mean([np.array([fn(g) for g in p["grid"]]).reshape(n, n) for p in P], 0)   # [bu, bm]
    return dict(gu=gu, gm=gm, field=field, n=len(P), graph=P[0]["graph"])


def rules(D):
    cs, el, fc = D["field"](lambda g: g["cosmooth"]), D["field"](lambda g: g["elbo"]), D["field"](lambda g: g["forecast"])
    nats = D["field"](lambda g: sum(g["u_nats"]) + sum(g["msg_nats"]))
    out = {"co-smoothing": np.unravel_index(np.argmin(cs), cs.shape),
           "−ELBO": np.unravel_index(np.argmin(el), el.shape),
           "forecast": np.unravel_index(np.argmin(fc), fc.shape)}
    ok = cs <= cs.min() + 0.02 * (cs.max() - cs.min())
    out["GECO (fit ≤ best+ε, min nats)"] = np.unravel_index(np.argmin(np.where(ok, nats, np.inf)), cs.shape)
    return out


MARK = {"co-smoothing": "o", "−ELBO": "s", "forecast": "^", "GECO (fit ≤ best+ε, min nats)": "*"}

ROWS = [("message share of information", lambda g: sum(g["msg_nats"]) / (sum(g["msg_nats"]) + sum(g["u_nats"]) + 1e-9), "Blues", (0, 1), False),
        ("inferred-input info, nats/bin", lambda g: sum(g["u_nats"]), "Greens", None, True),
        ("message info, nats/bin", lambda g: sum(g["msg_nats"]), "Purples", None, True),
        ("target-region fit R² (GT)", None, "Blues", (0, 1), False),
        ("effectome vs GT", None, "Blues", (0, 1), False),
        ("silencing gain (GT; 1 = right size)", lambda g: np.mean([v for k, v in g.get("silence", {}).items()]) if g.get("silence") else np.nan, "Blues", (0, 1), False),
        ("−ELBO(no comm) − −ELBO(comm), ×1e3", None, "RdBu", None, False)]

fig, axs = plt.subplots(len(ROWS), 3, figsize=(15, 4.1 * len(ROWS)))
for c, data in enumerate(DATA):
    D, N = load(f"{TAG}_{data}_yoto_s*"), load(f"{TAG}_{data}_yoto_nocomm_s*")
    if D is None:
        continue
    gu, gm = D["gu"], D["gm"]
    ext = [gu[0], gu[-1], gm[0], gm[-1]]
    R = rules(D)
    for row, (ttl, fn, cmap, lim, logc) in enumerate(ROWS):
        a = axs[row, c]
        if row == 3:
            fn = lambda g, d=data: np.mean([g["fit"][r] for r in TGT[d]])
        if row == 4:
            fn = (lambda g: g["eff_cos"]) if D["graph"] else (lambda g: g["eff_false_share"])
            ttl_ = "effectome cosine with GT graph" if D["graph"] else "false-effect share (no true links; 0 = right)"
        else:
            ttl_ = ttl
        if row == 6:
            if N is None:
                a.axis("off"); continue
            Z = (N["field"](lambda g: g["elbo"]) - D["field"](lambda g: g["elbo"])) * 1e3
            v = np.nanmax(np.abs(Z)); lim = (-v, v)
        else:
            Z = D["field"](fn)
        if logc:
            Z = np.log10(np.maximum(Z, 1e-4)); ttl_ = "log10 " + ttl_
        im = a.imshow(Z.T, origin="lower", extent=ext, aspect="auto", cmap=cmap,
                      vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
        plt.colorbar(im, ax=a, fraction=0.046)
        for name, (i, j) in R.items():
            a.scatter(gu[i], gm[j], marker=MARK[name], s=110, facecolor="white", edgecolor="#222", lw=1.3, zorder=3,
                      label=name)
        a.set_title(f"{ttl_}\n{TITLE[data]}", fontsize=9)
        a.set_xlabel("log10 β_u (input price)", fontsize=8); a.set_ylabel("log10 β_m (message price)", fontsize=8)
        if row == 0 and c == 0:
            a.legend(fontsize=7, loc="upper left", framealpha=0.9)
fig.suptitle(f"{TAG}: phase diagrams from price-conditioned fits (comm model unless stated; mean over seeds); "
             "markers = where each data-only selection rule picks", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.985))
out = os.path.join(RUNS, f"{TAG}_phase.png")
fig.savefig(out, dpi=75)
print(out)
for data in DATA:
    D = load(f"{TAG}_{data}_yoto_s*")
    if D is None:
        continue
    print(data)
    for name, (i, j) in rules(D).items():
        g = lambda key: D["field"](key)[i, j]
        print(f"  {name:32s} lbu {D['gu'][i]:+.2f} lbm {D['gm'][j]:+.2f}  fit "
              f"{g(lambda q: np.mean([q['fit'][r] for r in TGT[data]])):.2f}  reliance {g(lambda q: q['reliance']):.2f}  "
              f"eff {'cos' if D['graph'] else 'false'} {g((lambda q: q['eff_cos']) if D['graph'] else (lambda q: q['eff_false_share'])):.2f}")
