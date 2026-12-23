"""Overnight 2026-12-22 grid 'ablate': input-encoder scope (own region, causal | all regions, bidirectional) x message
delay (legacy 2 steps | same step), inputs inferred. Reads runs/ablate_*/ceil_score.json + metrics.json.

  python analyze_ablate.py     -> runs/ablate_summary.json + runs/ablate_summary.png
"""
import os, sys, glob, json, re
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS

NETS = [("relay_n05", "IRCB relay"), ("mrnn_chain", "RNN chain"), ("mrnn_comm", "RNN comm"), ("evmotor", "evidence→motor"),
        ("mrnn_nocomm", "no-comm control"), ("mrnn_common", "common-drive control")]
CELLS = [("causal_lag2", "own region,\npast, delay 2"), ("causal_lag0", "own region,\npast, same step"),
         ("global_lag2", "all regions,\nbidir, delay 2"), ("global_lag0", "all regions,\nbidir, same step")]
# wave 3: shared input priced once (_sh2) and closed-loop (controller) posterior
W3NETS = [("mrnn_common", "common-drive control\n(should be 0)"), ("mrnn_nocomm", "no-comm control\n(should be 0)"),
          ("mrnn_chain", "RNN chain"), ("mrnn_comm", "RNN comm"), ("relay_n05", "IRCB relay")]
W3CELLS = [("causal_lag2", "own region\n(default)"), ("global_lag2", "all regions"), ("global_lag2_sh2", "all regions\n+ shared input"),
           ("closed_lag2", "closed-loop"), ("closed_lag2_sh2", "closed-loop\n+ shared input"), ("closed_lag0", "closed-loop\nsame step")]
REF = {"relay_n05": (0.33, "true-network refit"), "mrnn_chain": (0.50, "true-start refit"), "mrnn_comm": (0.53, "true-start refit")}


def cos_score(m):
    """co-smoothing: held-out-neuron quality, mean over regions (bits/spike for Poisson; else held-out R^2)."""
    b = m.get("bps_heldout")
    if b:
        v = [x for x in b.values() if x is not None and np.isfinite(x)]
        if v:
            return float(np.mean(v))
    r = m.get("r2_clean", {})
    v = [x.get("held_out") for x in (r.values() if isinstance(r, dict) else r) if isinstance(x, dict) and x.get("held_out") is not None]
    return float(np.mean(v)) if v else float("nan")


def load():
    rows = []
    for rd in sorted(glob.glob(os.path.join(RUNS, "ablate_*"))):
        if not os.path.isdir(rd) or not os.path.exists(os.path.join(rd, "ceil_score.json")):
            continue
        b = os.path.basename(rd)[len("ablate_"):]
        mt = re.match(r"(.+?)_(causal|global|known|closed|closedcd)_lag(\d)(?:_sh(\d))?(_nocomm)?_s(\d)$", b)
        if not mt:
            continue
        sc = json.load(open(os.path.join(rd, "ceil_score.json")))
        me = json.load(open(os.path.join(rd, "metrics.json")))
        sil = list(sc.get("silence", {}).values())
        rows.append(dict(data=mt.group(1), cell=f"{mt.group(2)}_lag{mt.group(3)}" + (f"_sh{mt.group(4)}" if mt.group(4) and mt.group(4) != "0" else ""),
                         nocomm=bool(mt.group(5)), seed=int(mt.group(6)), reliance=sc["reliance"], fit=float(np.mean(sc["fit"])),
                         silence=sc.get("silence", {}), eff_cos=sc.get("eff_cos"), eff_false=sc.get("eff_false"),
                         msg_rec=sc.get("msg_rec", {}), cos=cos_score(me), test_nll=me.get("test_nll") if me.get("test_nll") is not None else float("nan")))
    return rows


def main():
    rows = load()
    json.dump(rows, open(os.path.join(RUNS, "ablate_summary.json"), "w"), indent=1)
    for d, _ in NETS:
        for c, _ in CELLS + W3CELLS[2:]:
            r = [x for x in rows if x["data"] == d and x["cell"] == c and not x["nocomm"]]
            n = [x for x in rows if x["data"] == d and x["cell"] == c and x["nocomm"]]
            if r:
                print(f"{d:12s} {c:12s} n={len(r)} rel {np.mean([x['reliance'] for x in r]):.3f} "
                      f"fit {np.mean([x['fit'] for x in r]):.3f} cos {np.mean([x['cos'] for x in r]):.4f} "
                      f"nll {np.mean([x['test_nll'] for x in r]):.5f}"
                      + (f" | nocomm n={len(n)} fit {np.mean([x['fit'] for x in n]):.3f} cos {np.mean([x['cos'] for x in n]):.4f}"
                         f" nll {np.mean([x['test_nll'] for x in n]):.5f}" if n else ""))
    for x in rows:
        if x["cell"].startswith("known"):
            print("known", x["cell"], x["seed"], "rel", round(x["reliance"], 3), "msg_rec", x["msg_rec"], "fit", round(x["fit"], 3))
    plot(rows)
    plot_select(rows)
    plot_select(rows, "lag0", "ablate_select_lag0.png")
    plot(rows, W3NETS, W3CELLS, "ablate_wave3.png", "MR-gnODE, inputs inferred: does a shared input / closed-loop posterior remove false communication?")


def plot(rows, NETS=NETS, CELLS=CELLS, fn="ablate_summary.png", title=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(NETS), figsize=(0.8 * len(CELLS) * len(NETS) + 1, 4.1), sharey=True)
    for ax, (d, ttl) in zip(axs, NETS):
        for i, (c, _) in enumerate(CELLS):
            v = [x["reliance"] for x in rows if x["data"] == d and x["cell"] == c and not x["nocomm"]]
            if v:
                ax.bar(i, np.mean(v), 0.65, color="#2a6fdb" if c in ("global_lag0", "closed_lag2_sh2") else "#9db8e8")
                ax.scatter(i + np.linspace(-.12, .12, len(v)), v, color="#1b3f80", s=12, zorder=3)
        if d in REF:
            ax.axhline(REF[d][0], color="#e08a1e", lw=1.5, ls="--")
            ax.text(len(CELLS) - .6, REF[d][0], REF[d][1], color="#e08a1e", fontsize=7, ha="right", va="bottom")
        if d == "relay_n05":
            ax.axhline(1.0, color="#555555", lw=1, ls=":"); ax.text(len(CELLS) - .6, 1.0, "truth", fontsize=7, ha="right", va="bottom")
        ax.set_title(ttl, fontsize=10)
        ax.set_xticks(range(len(CELLS))); ax.set_xticklabels([l for _, l in CELLS], fontsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("reliance (fit lost when messages are cut)")
    fig.suptitle((title or "MR-gnODE, inputs inferred: input-encoder scope × message delay") +
                 "\n(bars = mean, dots = seeds; controls should stay at 0)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(RUNS, fn), dpi=130)


def plot_select(rows, lag="lag2", fn="ablate_select.png"):
    """Selection rule: closed-loop encoder fit with and without the shared input; keep whichever co-smooths better."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nets = [("mrnn_common", "common drive\n(truth: no comm)"), ("mrnn_nocomm", "independent\n(truth: no comm)"),
            ("mrnn_chain", "RNN chain\n(truth: comm)"), ("mrnn_comm", "RNN comm\n(truth: comm)"),
            ("relay_n05", "IRCB relay\n(truth: comm)")]
    # the true network's own reliance (frozen true weights, known inputs; ceilings/truthgtfrz_*_known_s0; relay: frozen truth)
    truth = {"mrnn_common": 0.0, "mrnn_nocomm": 0.0, "mrnn_chain": 0.74, "mrnn_comm": 0.89, "relay_n05": 1.0}
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    out = {}
    for i, (d, _) in enumerate(nets):
        lg = "lag0" if d == "relay_n05" else lag          # relay: always same-step messages
        a = {x["seed"]: x for x in rows if x["data"] == d and x["cell"] == f"closed_{lg}" and not x["nocomm"]}
        b = {x["seed"]: x for x in rows if x["data"] == d and x["cell"] == f"closed_{lg}_sh2" and not x["nocomm"]}
        ss = sorted(set(a) & set(b))
        dc = [1e3 * (b[k]["cos"] - a[k]["cos"]) for k in ss]
        pick = [b[k]["reliance"] if b[k]["cos"] > a[k]["cos"] else a[k]["reliance"] for k in ss]
        out[d] = dict(seeds=ss, dcos=dc, rel_no=[a[k]["reliance"] for k in ss], rel_sh=[b[k]["reliance"] for k in ss], picked=pick)
        ax[0].bar(i, np.mean(dc), 0.6, color="#9db8e8"); ax[0].scatter(i + np.linspace(-.1, .1, len(dc)), dc, color="#1b3f80", s=14, zorder=3)
        for j, (v, c, lab) in enumerate([(out[d]["rel_no"], "#9db8e8", "closed-loop"), (out[d]["rel_sh"], "#e8b46d", "closed-loop + shared input"),
                                         (pick, "#2a6fdb", "picked by co-smoothing")]):
            x = i + (j - 1) * 0.26
            ax[1].bar(x, np.mean(v), 0.24, color=c, label=lab if i == 0 else None)
            ax[1].scatter(x + np.linspace(-.05, .05, len(v)), v, color="#333333", s=9, zorder=3)
        ax[1].plot([i - .42, i + .42], [truth[d]] * 2, color="#e08a1e", lw=2, label="true network" if i == 0 else None)
    ax[0].axhline(0, color="#555555", lw=1)
    ax[0].set_ylabel("co-smoothing gain from shared input\n(×10⁻³; > 0: keep the shared input)")
    ax[1].set_ylabel("reliance (fit lost when messages are cut)")
    for a_ in ax:
        a_.set_xticks(range(len(nets))); a_.set_xticklabels([l for _, l in nets], fontsize=8); a_.spines[["top", "right"]].set_visible(False)
    ax[1].legend(fontsize=7, frameon=False, loc="upper left")
    ax[0].set_title("does the shared input help co-smoothing?", fontsize=10)
    ax[1].set_title("reliance with and without it, and the pick", fontsize=10)
    fig.suptitle("MR-gnODE, inputs inferred, closed-loop encoder, " + ("same-step messages" if lag == "lag0" else "messages delayed 2 steps")
                 + " (relay: same step; dots = seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(RUNS, fn), dpi=130)
    json.dump(out, open(os.path.join(RUNS, fn.replace(".png", ".json")), "w"), indent=1)
    for d, v in out.items():
        print("select", lag, d, {k: np.round(x, 3).tolist() for k, x in v.items()})


if __name__ == "__main__":
    main()
