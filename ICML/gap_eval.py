"""Inference gap, evaluation: does a better posterior stop the bias against communication on the relay?

For each posterior family (open-loop bidir GRU | closed-loop controller) x training bound (ELBO | IWAE K=4), on the
IRCB relay true family with inputs inferred (relay_n05):
  * reliance of fits started at the truth and at random  (does training stay at / find communication?)
  * the frozen truth's deficit vs the best refit of the SAME family, per test trial, on
      test ELBO (K=8), test IWAE bound (K=32, the fit's own posterior as proposal), co-smoothing NLL (held-out neurons)
    (positive deficit = the truth loses; 0 = the bias is gone)

  python gap_eval.py [data]          -> ceilings/gap_eval_<data>.json + gap_eval_<data>.png
"""
import os, sys, json, glob, math, re
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from train import pack, dev
from truth_class import CEIL, build
from tie_eval import held_mask

torch.set_grad_enabled(False)
DATA = sys.argv[1] if len(sys.argv) > 1 else "relay_n05"
KE, KI = 8, 32
FAM = {"": "open-loop, ELBO", "_cl": "closed-loop, ELBO", "_iw4": "open-loop, IWAE-4", "_cl_iw4": "closed-loop, IWAE-4"}


def parse(rd):
    b = os.path.basename(rd)
    mt = re.match(r"truth(gt)?(frzo|frz)?(_cl)?(_iw\d+)?_" + DATA + r"_inferred_s(\d+)$", b)
    if not mt:
        return None
    start = {"frz": "truth", "frzo": "truth+D input"}.get(mt.group(2), "true start" if mt.group(1) else "random start")
    return (mt.group(3) or "") + (mt.group(4) or ""), start, int(mt.group(5))


def evaluate(rd, d, obs, held_in):
    cfg = json.load(open(os.path.join(rd, "result.json")))
    m = build(DATA, d, False, cfg["ic_bins"], cfg.get("post", "open")).to(dev)
    m.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=dev)); m.eval()
    ent = obs.shape[1] * obs.shape[2] * obs.shape[3]
    ho = (1 - held_in)[None, None]
    z = torch.zeros(1, device=dev)
    elbo, iw, cos = [], [], []
    for i in range(0, len(obs), 64):
        o = obs[i:i + 64]
        x = z.expand(o.shape[0], o.shape[1], 2, m.u_dim)
        r0 = m(o, x, held_in, sample=False)
        cos.append((m.nll(r0["y"], o) * ho).sum((1, 2, 3)).cpu().numpy())
        e, lw = [], []
        for k in range(max(KE, KI)):
            r = m(o, x, held_in, sample=True)
            nll = m.nll(r["y"], o).sum((1, 2, 3))
            if k < KE:
                e.append((nll + r["kl"]).cpu().numpy())
            lw.append((-nll + r["lpq"]).cpu().numpy())
        elbo.append(np.mean(e, 0))
        lw = np.stack(lw)
        mx = lw.max(0)
        iw.append(-(mx + np.log(np.exp(lw - mx).mean(0))))
    return dict(reliance=cfg["reliance"], elbo=np.concatenate(elbo), iwae=np.concatenate(iw), cos=np.concatenate(cos))


def main():
    d = synth.load(DATA)
    obs_np, _ = pack(d)
    te = d["meta"]["splits"]["test"]
    obs = torch.tensor(obs_np[te], device=dev)
    held_in = held_mask(d, torch.tensor(obs_np[:1]))
    res = {}
    for rd in sorted(glob.glob(os.path.join(CEIL, f"truth*_{DATA}_inferred_s*"))):
        p = parse(rd)
        if p is None or p[0] not in FAM or not os.path.exists(os.path.join(rd, "result.json")):
            continue
        r = evaluate(rd, d, obs, held_in)
        res.setdefault(p[0], []).append(dict(start=p[1], seed=p[2], **r))
        print(f"{FAM[p[0]]:22s} {p[1]:14s} s{p[2]} rel {r['reliance']:.2f} | -ELBO {r['elbo'].mean():.1f} "
              f"-IWAE {r['iwae'].mean():.1f} cos {r['cos'].mean():.1f} nats/trial", flush=True)
    summ = {}
    for f, fits in res.items():
        tr = [x for x in fits if x["start"] == "truth"]
        ref = [x for x in fits if x["start"] in ("true start", "random start")]
        s = dict(label=FAM[f], fits=[dict(start=x["start"], seed=x["seed"], reliance=x["reliance"],
                                          elbo=float(x["elbo"].mean()), iwae=float(x["iwae"].mean()),
                                          cos=float(x["cos"].mean())) for x in fits])
        if tr and ref:
            for key in ("elbo", "iwae", "cos"):
                best = min(ref, key=lambda x: x[key].mean())
                dlt = tr[0][key] - best[key]                       # per trial; > 0: the truth loses
                s[f"deficit_{key}"] = [float(dlt.mean()), float(dlt.std() / np.sqrt(len(dlt)))]
        summ[f] = s
    json.dump(summ, open(os.path.join(CEIL, f"gap_eval_{DATA}.json"), "w"), indent=1)
    plot(summ)


def plot(summ):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [f for f in FAM if f in summ]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    col = {"truth": "#2a6fdb", "truth+D input": "#7b4fc9", "true start": "#e08a1e", "random start": "#9a9a9a"}
    for i, f in enumerate(order):
        for x in summ[f]["fits"]:
            ax[0].scatter(i + {"truth": -.2, "truth+D input": -.07, "true start": .07, "random start": .2}[x["start"]],
                          x["reliance"], color=col[x["start"]], s=40, zorder=3)
    for k, c in col.items():
        ax[0].scatter([], [], color=c, label=k)
    ax[0].axhline(1, color="#2a6fdb", lw=1, ls=":")
    ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels([FAM[f] for f in order], fontsize=8, rotation=15)
    ax[0].set_ylabel("reliance (truth = 1)"); ax[0].set_title("does training keep / find communication?", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    w = 0.25
    for j, (key, c) in enumerate([("elbo", "#555555"), ("iwae", "#2a6fdb"), ("cos", "#e08a1e")]):
        for i, f in enumerate(order):
            if f"deficit_{key}" in summ[f]:
                m_, se = summ[f][f"deficit_{key}"]
                ax[1].bar(i + (j - 1) * w, m_, w * 0.9, yerr=2 * se, color=c, label={"elbo": "test ELBO", "iwae": "test IWAE-32",
                                                                                   "cos": "co-smoothing"}[key] if i == 0 else None)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(range(len(order))); ax[1].set_xticklabels([FAM[f] for f in order], fontsize=8, rotation=15)
    ax[1].set_ylabel("truth's deficit vs best refit (nats/trial)")
    ax[1].set_title("> 0: the data-generating network loses to a refit", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{DATA}, inputs inferred: inference family vs the bias against communication", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(CEIL, f"gap_eval_{DATA}.png"), dpi=130)


if __name__ == "__main__":
    main()
