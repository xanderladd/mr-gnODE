"""Held-out test on Chen 2024: predict the downstream effect of ALM photoinhibition from a model fit on CONTROL trials.

The photoinhibition trials were never seen in training (chen_convert.py keeps them in a separate file).
Model prediction, on the held-out control test trials (posterior means, no sampling):
  1. intact pass, recording every step's inferred input (task + shared)
  2. replay the same inputs and zero every channel leaving ALM from stim onset on (inputs cannot compensate)
  predicted effect = cut - intact, per downstream neuron.
Observed effect = mean over photoinhibition trials - mean over all control trials, per neuron.
Window: 20-120 ms after onset (Chen's downstream window; bins 1-4 after the onset bin at 25 ms). Also the full
time course per region.
Scores per downstream region: Pearson r across neurons (pred vs obs effect), the observed effect's split-half
reliability (noise ceiling for r), population-mean effect (pred vs obs) and regression gain.

Linear baseline (same split): ridge from the last 4 bins of ALM counts to each downstream neuron's count, fit on
control train trials; predicted effect = prediction from the photoinhibition trials' MEASURED ALM minus prediction
from control ALM (this baseline sees the measured silenced ALM; ours only cuts ALM's messages).

  python chen_perturb.py "chen_explore_*"            -> perturb_chen.json in each run dir + table
"""
import os, sys, json, glob
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, SYNTH
import synth
from train import pack, dev
from perturb_eval import load_run

WIN = slice(1, 5)          # bins after the onset bin: 25-125 ms


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def load_stim(data, R):
    z = np.load(os.path.join(SYNTH, data + "_stim.npz"))
    return [z[f"obs_{r}"] for r in range(R)]


@torch.no_grad()
def model_effect(m, obs, inp, held_in, sb):
    m.u_rec = []
    base = m(obs, inp, held_in, sample=False)["y"]
    rec = m.u_rec
    m.u_rec = None
    cm = torch.ones(m.C, device=dev)
    cm[m.src == 0] = 0                                    # ALM = region 0: every outgoing channel
    m.u_fix, m.cut_from = rec, sb
    cut = m(obs, inp, held_in, cmask=cm, sample=False)["y"]
    m.u_fix, m.cut_from = None, None
    return m.rate(base).cpu().numpy(), m.rate(cut).cpu().numpy()      # [B,T,R,n] counts/bin


def ridge_effect(d, sobs, sp, R, lags=4, lam=1e-1):
    alm = d["obs"][0]
    def X_of(a):
        B, T, n = a.shape
        X = np.zeros((B, T, lags * n), np.float32)
        for k in range(1, lags + 1):
            X[:, k:, (k - 1) * n:k * n] = a[:, :-k]
        return X
    tr = sp["train"]
    X = X_of(alm[tr]).reshape(-1, lags * alm.shape[-1])
    mx, sx = X.mean(0), X.std(0) + 1e-6
    A = (X - mx) / sx
    out = {}
    for r in range(1, R):
        Y = d["obs"][r][tr].reshape(-1, d["obs"][r].shape[-1])
        my = Y.mean(0)
        W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Y - my))
        pc = ((X_of(alm) - mx) / sx) @ W + my
        ps = ((X_of(sobs[0]) - mx) / sx) @ W + my
        out[r] = ps.mean(0) - pc.mean(0)                                  # [T, n]
    return out


def main(patterns):
    rows = []
    for pat in patterns:
        for rd in sorted(glob.glob(os.path.join(RUNS, pat))):
            if not os.path.exists(os.path.join(rd, "metrics.json")):
                continue
            cfg = json.load(open(os.path.join(rd, "config.json")))
            d = synth.load(cfg["data"])
            meta, R = d["meta"], len(d["meta"]["regions"])
            sp, sb, bin_s = meta["splits"], meta["stim_bin"], meta["bin_s"]
            sobs = load_stim(cfg["data"], R)
            obs, _ = pack(d)
            te = sp["test"]
            m, held_in, a = load_run(rd, d)
            inp = torch.tensor(d["inp"][te], device=dev)
            if a.get("no_task_inp"):
                inp = torch.zeros_like(inp)
            base, cut = model_effect(m, torch.tensor(obs[te], device=dev), inp, held_in, sb)
            rb = ridge_effect(d, sobs, sp, R)
            res = dict(run=os.path.basename(rd), data=cfg["data"], regions={})
            for r in range(1, R):
                n = d["obs"][r].shape[-1]
                obs_eff = (sobs[r].mean(0) - d["obs"][r].mean(0)) / bin_s                 # [T,n] Hz
                pred_eff = (cut[:, :, r, :n] - base[:, :, r, :n]).mean(0) / bin_s
                lin_eff = rb[r] / bin_s
                w = slice(sb + WIN.start, sb + WIN.stop)
                o, p, l = obs_eff[w].mean(0), pred_eff[w].mean(0), lin_eff[w].mean(0)
                h = np.random.default_rng(0).permutation(len(sobs[r]))
                h1, h2 = [(sobs[r][i][:, w].mean((0, 1)) - d["obs"][r][:, w].mean((0, 1))) / bin_s
                          for i in (h[::2], h[1::2])]
                res["regions"][meta["regions"][r]] = dict(
                    n=n, r_model=pearson(p, o), r_linear=pearson(l, o), split_half=pearson(h1, h2),
                    mean_obs=float(o.mean()), mean_model=float(p.mean()), mean_linear=float(l.mean()),
                    gain_model=float((p * o).sum() / (o * o).sum()), gain_linear=float((l * o).sum() / (o * o).sum()),
                    tc_obs=obs_eff.mean(1).tolist(), tc_model=pred_eff.mean(1).tolist(), tc_linear=lin_eff.mean(1).tolist())
            json.dump(res, open(os.path.join(rd, "perturb_chen.json"), "w"))
            for reg, v in res["regions"].items():
                print(f"{res['run'][:60]:60s} {reg:9s} n{v['n']:4d}  r model {v['r_model']:+.2f} linear {v['r_linear']:+.2f}"
                      f" (split-half {v['split_half']:+.2f})  mean Hz obs {v['mean_obs']:+.2f} model {v['mean_model']:+.2f}"
                      f" linear {v['mean_linear']:+.2f}", flush=True)
            rows.append(res)
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
