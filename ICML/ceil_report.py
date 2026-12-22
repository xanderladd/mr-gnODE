"""Report every measure as a fraction of its identifiability ceiling (user item 2).

Ceilings (ceilings/):
  oracle.json                  supervised oracle: rate fit, input recovery (data limit; ceil_oracle.py)
  truthgt_<data>_<inputs>_s0   true model family started at the true parameters and refit to the same data
                               (structure: silencing, reliance, effectome, message recovery; truth_class.py --init gt)
  truth_<data>_<inputs>_s0     same family from a random start (optimisation-limited; shown for reference)
Ours: sweep grid "ceil" (20-bin IC window, L1 lin messages), scored with the same ceil_score.

  fit       mean over regions of R^2 / oracle R^2            (known: oracle with inputs; inferred: without)
  input     mean over input-receiving regions, lag-tolerant own-input R^2 / own-region oracle   (inferred only)
  silence   mean over GT silencing pairs of gain / ceiling gain
  reliance  reliance / ceiling reliance
  effectome rate-space eff_cos / ceiling eff_cos
  message   mean over GT links of message-recovery R^2 / ceiling's
Datasets without GT links (common, nocomm) have no fraction for structure; their false reliance is plotted instead.

  python ceil_report.py            (scores any unscored runs first; writes ceilings/report.json + ceil_fractions.png)
"""
import os, sys, json, glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
from truth_class import CEIL

DATA = ["evmotor", "mrnn_chain", "mrnn_comm", "mrnn_common", "mrnn_nocomm"]
LINKED = ["evmotor", "mrnn_chain", "mrnn_comm"]
MEAS = ["fit", "input", "silence", "reliance", "effectome", "message"]


def score_ours():
    import torch, synth
    from perturb_eval import load_run
    from ceil_score import score_mrgnode
    rds = [r for r in sorted(glob.glob(os.path.join(RUNS, "ceil_*"))) if os.path.exists(os.path.join(r, "metrics.json"))
           and not os.path.exists(os.path.join(r, "ceil_score.json"))]
    cache = {}
    for i, rd in enumerate(rds):
        cfg = json.load(open(os.path.join(rd, "config.json")))
        if cfg["data"] not in cache:
            cache[cfg["data"]] = synth.load(cfg["data"])
        d = cache[cfg["data"]]
        m, held_in, _ = load_run(rd, d)
        res = score_mrgnode(m, held_in, d, cfg["data"], inp_known=not cfg.get("no_task_inp"))
        json.dump(res, open(os.path.join(rd, "ceil_score.json"), "w"), indent=1)
        print(f"scored [{i + 1}/{len(rds)}] {os.path.basename(rd)}", flush=True)
        del m; torch.cuda.empty_cache()


def ratio(a, b):
    return float(a / b) if b is not None and abs(b) > 1e-6 else float("nan")


def fractions(ours, metr, ceil, orac, data, cond):
    f = {}
    ref = orac[f"rates_{cond}"]
    f["fit"] = float(np.mean([ratio(a, b) for a, b in zip(ours["fit"], ref)]))
    if cond == "inferred":
        rr = [ratio(metr["u_recovery"][str(r)]["own_input_lag"], v) for r, v in orac["input_own"].items()
              if "own_input_lag" in metr["u_recovery"].get(str(r), {})]
        f["input"] = float(np.mean(rr)) if rr else float("nan")
    else:
        f["input"] = float("nan")
    if data in LINKED:
        ks = [k for k in ceil["silence"] if k in ours["silence"]]
        f["silence"] = float(np.mean([ratio(ours["silence"][k], ceil["silence"][k]) for k in ks]))
        f["reliance"] = ratio(ours["reliance"], ceil["reliance"])
        f["effectome"] = ratio(ours["eff_cos"], ceil["eff_cos"])
        f["message"] = float(np.mean([ratio(ours["msg_rec"][k], ceil["msg_rec"][k]) for k in ceil["msg_rec"]]))
    else:
        for k in ("silence", "reliance", "effectome", "message"):
            f[k] = float("nan")
    return f


def main():
    if "--no-score" not in sys.argv:
        score_ours()
    orac = json.load(open(os.path.join(CEIL, "oracle.json")))
    rep = {}
    for data in DATA:
        for cond in ("known", "inferred"):
            cf = os.path.join(CEIL, f"truthgt_{data}_{cond}_s0", "result.json")
            if not os.path.exists(cf):
                continue
            ceil = json.load(open(cf))
            cr = os.path.join(CEIL, f"truth_{data}_{cond}_s0", "result.json")
            rand = json.load(open(cr)) if os.path.exists(cr) else None
            rows = []
            for s in (0, 1):
                rd = os.path.join(RUNS, f"ceil_{data}_{cond}_s{s}")
                rdn = os.path.join(RUNS, f"ceil_{data}_{cond}_nocomm_s{s}")
                if not os.path.exists(os.path.join(rd, "ceil_score.json")):
                    continue
                ours = json.load(open(os.path.join(rd, "ceil_score.json")))
                metr = json.load(open(os.path.join(rd, "metrics.json")))
                nc = json.load(open(os.path.join(rdn, "ceil_score.json"))) if os.path.exists(os.path.join(rdn, "ceil_score.json")) else None
                rows.append(dict(seed=s, frac=fractions(ours, metr, ceil, orac[data], data, cond), ours=ours,
                                 nocomm_fit=nc["fit"] if nc else None))
            rep[f"{data}|{cond}"] = dict(ceiling=ceil, random_start=rand, oracle=orac[data], runs=rows)
    json.dump(rep, open(os.path.join(CEIL, "report.json"), "w"), indent=1)
    plot(rep)


def plot(rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    keys = [k for k in rep if rep[k]["runs"]]
    M = np.array([[np.nanmean([r["frac"][m] for r in rep[k]["runs"]]) for m in MEAS] for k in keys])
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f1ea", "#9ec5e8", "#1f5fa8", "#0b2e5c"])
    cmap.set_bad("#ffffff")
    fig = plt.figure(figsize=(12, 0.5 * len(keys) + 2.6))
    ax = fig.add_axes([0.2, 0.16, 0.46, 0.74])
    ax.imshow(np.ma.masked_invalid(np.clip(M, 0, 1.2)), cmap=cmap, vmin=0, vmax=1.2, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = "n/a" if np.isnan(v) else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="#888888" if np.isnan(v) else ("white" if v > 0.7 else "#222222"))
    ax.set_xticks(range(len(MEAS))); ax.set_xticklabels(MEAS)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([k.replace("|", " · inputs ") for k in keys], fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("MR-gnODE as a fraction of the identifiability ceiling (1 = as good as identifiable)", fontsize=10, loc="left")
    # false communication where there is none
    ax2 = fig.add_axes([0.82, 0.16, 0.16, 0.74])
    fk = [k for k in keys if k.split("|")[0] not in LINKED]
    y = np.arange(len(fk))
    ours = [np.mean([r["ours"]["reliance"] for r in rep[k]["runs"]]) for k in fk]
    ceil = [rep[k]["ceiling"]["reliance"] for k in fk]
    ax2.barh(y - 0.18, ours, 0.34, color="#1f5fa8", label="MR-gnODE")
    ax2.barh(y + 0.18, ceil, 0.34, color="#b9b2a4", label="ceiling fit")
    ax2.set_yticks(y); ax2.set_yticklabels([k.replace("mrnn_", "").replace("|", "\n") for k in fk], fontsize=8)
    ax2.invert_yaxis(); ax2.axvline(0, color="#444", lw=0.8)
    ax2.set_title("false reliance (GT = 0)", fontsize=10, loc="left")
    ax2.legend(fontsize=8, frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.text(0.02, 0.03, "ceilings: fit = supervised oracle on GT rates; input = own-region oracle; structure = true model family "
             "started at the true parameters and refit to the same data.\n20-bin IC window, seeds 0-1 averaged. "
             "Values > 1: our fit beats the refit truth on that measure.", fontsize=8, color="#555")
    out = os.path.join(CEIL, "ceil_fractions.png")
    fig.savefig(out, dpi=150); print(out)
    plot_band(rep)


def plot_band(rep):
    """structure is a BAND, not a point: the true family refit from the true parameters and from a random start
    reach (nearly) the same ELBO with different structure. Show ours inside that band."""
    import matplotlib.pyplot as plt
    rows, rrows = [], []
    for k, v in rep.items():
        data, cond = k.split("|")
        if data not in LINKED or not v["runs"] or v["random_start"] is None:
            continue
        g, r = v["ceiling"], v["random_start"]
        dE = (r["best_val"] - g["best_val"]) * 1e3
        lab = f"{data.replace('mrnn_', '')} · {cond}"
        for lk in g["silence"]:
            rows.append((f"{lab} · {lk.replace('->', '→')}", g["silence"][lk], r["silence"].get(lk, np.nan),
                         [x["ours"]["silence"].get(lk, np.nan) for x in v["runs"]], dE))
        rrows.append((lab, g["reliance"], r["reliance"], [x["ours"]["reliance"] for x in v["runs"]], dE))
    fig, axs = plt.subplots(1, 2, figsize=(12, 0.32 * len(rows) + 2.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for ax, rr, title in ((axs[0], rows, "silencing gain (in-silico ÷ GT; 1 = exact)"),
                          (axs[1], rrows, "reliance (target R² lost when all messages are cut)")):
        y = np.arange(len(rr))
        for i, (lab, g, r, ours, dE) in enumerate(rr):
            ax.plot([min(g, r), max(g, r)], [i, i], color="#d9d3c7", lw=6, solid_capstyle="round", zorder=1)
            ax.scatter([g], [i], s=60, color="#5b5346", zorder=3, label="true family, true start" if i == 0 else None)
            ax.scatter([r], [i], s=60, facecolor="white", edgecolor="#5b5346", lw=1.5, zorder=3,
                       label="true family, random start" if i == 0 else None)
            ax.scatter(ours, [i] * len(ours), s=40, color="#1f5fa8", zorder=4, label="MR-gnODE (2 seeds)" if i == 0 else None)
        ax.set_yticks(y); ax.set_yticklabels([t[0] for t in rr], fontsize=8); ax.invert_yaxis()
        ax.axvline(0, color="#999", lw=0.8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="x", color="#eee"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for i, t in enumerate(rrows):
        axs[1].text(1.02, i, f"ΔELBO {t[4]:+.2f}", transform=axs[1].get_yaxis_transform(), fontsize=7.5, va="center", color="#555")
    axs[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.text(0.01, 0.01, "Grey bar = range of structure the true model family reaches. ΔELBO = random-start minus true-start "
             "validation −ELBO per entry ×1e3 (negative: the data prefer the random-start structure; ~0: indistinguishable).",
             fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.04, 0.95, 1))
    out = os.path.join(CEIL, "ceil_band.png")
    fig.savefig(out, dpi=150); print(out)


if __name__ == "__main__":
    main()
