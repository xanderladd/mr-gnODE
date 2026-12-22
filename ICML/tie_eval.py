"""Is the true-start vs random-start ELBO tie real? Test-set evidence of every true-family fit, per trial.

  python tie_eval.py [--set mrnn|relay] [--plot]   # ceilings/truth*_<set datasets>_* fits -> tie_eval[_relay].json + tie[_relay].png

Per test trial: ELBO (K posterior samples; NLL over all neurons + KL, per entry) and co-smoothing NLL (held-out
neurons, posterior mean; the encoder never sees them). Paired differences between fits are taken trial by trial, so
the standard error is over trials; the spread across seeds/starts shows optimisation variability.
"""
import os, sys, glob, json, re
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from train import pack, dev
from truth_class import CEIL, build

K = 8
SETS = {"mrnn": ["mrnn_chain", "mrnn_comm"], "relay": ["relay_n01", "relay_n05"]}
TITLE = {"mrnn_chain": "chain", "mrnn_comm": "comm", "relay_n01": "relay (obs sd .01)", "relay_n05": "relay (obs sd .05)"}
SET = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "mrnn"
SFX = "" if SET == "mrnn" else "_" + SET
torch.set_grad_enabled(False)


def held_mask(d, obs, frac=0.2):
    rng = np.random.default_rng(1234)
    h = torch.ones(obs.shape[2], obs.shape[3], device=dev)
    for r, o in enumerate(d["obs"]):
        h[r, rng.choice(o.shape[-1], int(round(frac * o.shape[-1])), replace=False)] = 0
    return h


def eval_fit(rd, d, obs, inp, held_in, te):
    cfg = json.load(open(os.path.join(rd, "result.json")))
    known = cfg["inputs"] == "known"
    m = build(cfg["data"], d, known, cfg["ic_bins"]).to(dev)
    m.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=dev)); m.eval()
    I = inp if known else torch.zeros_like(inp)
    ent = obs.shape[1] * obs.shape[2] * obs.shape[3]
    ho = (1 - held_in)[None, None]
    elbo, cos = [], []
    for i in range(0, len(te), 128):
        ix = te[i:i + 128]
        o, x = obs[ix], I[ix]
        out0 = m(o, x, held_in, sample=False)
        cos.append(((m.nll(out0["y"], o) * ho).sum((1, 2, 3)) / ho.sum()).cpu().numpy())
        ll = []
        for _ in range(K):
            out = m(o, x, held_in, sample=True)
            ll.append((m.nll(out["y"], o).mean((1, 2, 3)) + out["kl"] / ent).cpu().numpy())
        elbo.append(np.mean(ll, 0))
    return dict(elbo=np.concatenate(elbo), cos=np.concatenate(cos), reliance=cfg["reliance"], init=cfg.get("init", "random"),
                seed=cfg["seed"], inputs=cfg["inputs"], data=cfg["data"], fit=cfg["fit"],
                ent=int(ent), nho=float(ho.sum()))


def main():
    out = {}
    for data in SETS[SET]:
        d = synth.load(data)
        te = d["meta"]["splits"]["test"]
        obs_np, _ = pack(d)
        obs = torch.tensor(obs_np, device=dev); inp = torch.tensor(d["inp"], device=dev)
        held_in = held_mask(d, obs)
        for rd in sorted(glob.glob(os.path.join(CEIL, f"truth*_{data}_*_s*"))):
            if not os.path.exists(os.path.join(rd, "result.json")):
                continue
            r = eval_fit(rd, d, obs, inp, held_in, te)
            out[os.path.basename(rd)] = r
            print(f"{os.path.basename(rd):40s} elbo {r['elbo'].mean():.6f}  cos {r['cos'].mean():.6f}  "
                  f"reliance {r['reliance']:.3f}", flush=True)
    # paired contrasts: every random-start fit vs every true-start fit of the same data/inputs
    con = {}
    for a, ra in out.items():
        if ra["init"] != "random":
            continue
        for b, rb in out.items():
            if rb["init"] == "gt" and rb["data"] == ra["data"] and rb["inputs"] == ra["inputs"]:
                for k in ("elbo", "cos"):
                    dd = ra[k] - rb[k]          # >0: random start explains test data worse
                    con.setdefault(f"{ra['data']}|{ra['inputs']}|{k}", []).append(
                        dict(rand=a, gt=b, mean=float(dd.mean()), se=float(dd.std(ddof=1) / np.sqrt(len(dd)))))
    js = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} for k, v in out.items()}
    json.dump(dict(fits=js, contrasts=con), open(os.path.join(CEIL, f"tie_eval{SFX}.json"), "w"), indent=1)
    for k, v in con.items():
        print(k, [f"{c['mean']:+.2e}±{c['se']:.1e}" for c in v])



def plot():
    """x: reliance of each fit; y: its test evidence relative to the mean true-start fit, nats per trial
    (ELBO over all neurons; co-smoothing over held-out neurons). Higher = explains held-out data better."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    J = json.load(open(os.path.join(CEIL, f"tie_eval{SFX}.json")))["fits"]
    conds = [(dn, inp) for inp in ("inferred", "known") for dn in SETS[SET]]
    fig, ax = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True)
    col = {"gt": "#2a6fb0", "random": "#d9822b", "gtfrz": "#555555", "gtfrzo": "#9b59b6"}
    for j, (dn, inp) in enumerate(conds):
        F = [f for f in J.values() if f["data"] == dn and f["inputs"] == inp]
        if not F:
            continue
        ent, nho = F[0].get("ent", 60 * 3 * 64), F[0].get("nho", 3 * 13)     # entries per trial; held-out neurons
        for i, (k, sc, lab) in enumerate((("elbo", ent, "test ELBO"), ("cos", nho, "co-smoothing (held-out neurons)"))):
            ref = np.mean([np.array(f[k]) for f in F if f["init"] == "gt"], 0)       # per trial
            a = ax[i, j]
            for f in F:
                v = (ref - np.array(f[k])) * sc                         # paired: log-lik gain per trial vs true start
                a.errorbar(f["reliance"], v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="o", ms=7,
                           color=col[f["init"]], mec="white", capsize=0)
            a.axhline(0, color="#999", lw=0.8, zorder=0)
            a.spines[["top", "right"]].set_visible(False)
            if i == 0:
                a.set_title(f"{TITLE[dn]}, inputs {inp}", fontsize=10)
            if j == 0:
                a.set_ylabel(f"{lab}\nnats/trial vs true start", fontsize=9)
            if i == 1:
                a.set_xlabel("reliance on communication")
    ax[0, 0].plot([], [], "o", color=col["gt"], label="started at true parameters")
    ax[0, 0].plot([], [], "o", color=col["random"], label="random start")
    if any(f["init"] == "gtfrz" for f in J.values()):
        ax[0, 0].plot([], [], "o", color=col["gtfrz"], label="true dynamics, frozen (only inputs inferred)")
    if any(f["init"] == "gtfrzo" for f in J.values()):
        ax[0, 0].plot([], [], "o", color=col["gtfrzo"], label="true dynamics frozen + D's own input")
    ax[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("True-model-family refits: test evidence vs how much each explanation relies on communication "
                 "(bars: paired SE over test trials)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(CEIL, f"tie{SFX}.png"), dpi=150)
    print("saved", os.path.join(CEIL, f"tie{SFX}.png"))


if __name__ == "__main__":
    plot() if "--plot" in sys.argv else (main(), plot())
