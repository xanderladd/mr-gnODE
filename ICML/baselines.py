"""Simple baselines for communication recovery on the synthetic datasets (known task inputs).

1 Granger (lagged ridge): for target t, predict its smoothed activity (top-p PCs) at bin tau from every region's top-p
  PCs at lags 1..L plus the known inputs at lags 0..L. Effect of s -> t = test R^2(full) - R^2(full without s).
  Effectome = that matrix; scored by cosine with the GT adjacency (or false-effect share if no links).
2 VAR rollout: one linear model z_{tau} = sum_l A_l z_{tau-l} + B u + c on all regions' PCs (fit on train trials,
  one-step). Open-loop rollout on test trials from the first L observed bins, inputs given -> predicted rates;
  fit = R^2 vs GT rates; silencing = rollout with the source's columns zeroed -> gain vs GT silencing.

  python baselines.py [datasets...]   -> runs/baselines.json + a printed table
"""
import os, sys, json
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, SYNTH
import synth

P, L, LAM = 8, 3, 1e-1


def ridge(X, Y, lam=LAM):
    mx, sx = X.mean(0), X.std(0) + 1e-6
    A = (X - mx) / sx
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Y - Y.mean(0)))
    return lambda Z: (Z - mx) / sx @ W + Y.mean(0)


def r2v(pred, true):
    return float(1 - ((pred - true) ** 2).sum() / ((true - true.mean(0)) ** 2).sum())


def lagmat(Z, lags):
    """Z [N,T,p] -> [N, T-L, p*len(lags)], rows tau = L..T-1, each block Z[:, tau-l]."""
    T = Z.shape[1]
    return np.concatenate([Z[:, L - l:T - l] for l in lags], -1)


def run(data):
    d = synth.load(data)
    sp = d["meta"]["splits"]; tr, te = np.array(sp["train"]), np.array(sp["test"])
    R = len(d["obs"]); poisson = d["meta"]["likelihood"] == "poisson"
    src_obs = d["clean"] if os.environ.get("BASELINE_CLEAN") else d["obs"]   # sanity check: noise-free input
    sm = [gaussian_filter1d(o, 2.0, axis=1) if (poisson and not os.environ.get("BASELINE_CLEAN")) else o for o in src_obs]
    # per-region PCA on train trials
    pcs, Z = [], []
    for r in range(R):
        X = sm[r][tr].reshape(-1, sm[r].shape[-1]); mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        V = Vt[:P].T; pcs.append((mu, V)); Z.append((sm[r] - mu) @ V)
    inp = d["inp"].reshape(len(d["inp"]), d["inp"].shape[1], -1)
    Ui = lagmat(inp, range(0, L + 1))
    feats = {r: lagmat(Z[r], range(1, L + 1)) for r in range(R)}
    graph = [tuple(g) for g in d["meta"]["graph"]]
    # 1 Granger
    E = np.zeros((R, R))
    for t in range(R):
        Y = Z[t][:, L:]
        def score(srcs):
            X = np.concatenate([feats[s] for s in srcs] + [Ui], -1)
            f = ridge(X[tr].reshape(-1, X.shape[-1]), Y[tr].reshape(-1, P))
            return r2v(f(X[te].reshape(-1, X.shape[-1])), Y[te].reshape(-1, P))
        full = score(list(range(R)))
        for s in range(R):
            if s != t:
                E[s, t] = max(0.0, full - score([q for q in range(R) if q != s]))
    pairs = [(s, t) for s in range(R) for t in range(R) if s != t]
    ev = np.array([E[s, t] for s, t in pairs]); gt = np.array([1.0 if p in graph else 0.0 for p in pairs])
    res = dict(effectome={f"{s}->{t}": float(E[s, t]) for s, t in pairs},
               eff_cos=float(ev @ gt / (np.linalg.norm(ev) * np.linalg.norm(gt) + 1e-12)) if gt.sum() else None,
               eff_false_share=float((ev * (1 - gt)).sum() / (ev.sum() + 1e-12)))
    # 2 VAR rollout
    Zall = np.concatenate(Z, -1)                                              # [N,T,R*P]
    X = np.concatenate([lagmat(Zall, range(1, L + 1)), Ui], -1)
    Y = Zall[:, L:]
    f = ridge(X[tr].reshape(-1, X.shape[-1]), Y[tr].reshape(-1, Y.shape[-1]))

    def rollout(zero_src=None):
        Zr = Zall[te].copy(); T = Zr.shape[1]
        for tau in range(L, T):
            past = np.concatenate([Zr[:, tau - l] for l in range(1, L + 1)], -1)
            if zero_src is not None:     # remove the source's influence on OTHER regions: use its zeroed copy as input
                past = past.copy()
                for l in range(L):
                    past[:, l * R * P + zero_src * P:l * R * P + (zero_src + 1) * P] = 0.0
            x = np.concatenate([past, Ui[te][:, tau - L]], -1)
            znew = f(x)
            if zero_src is not None:     # the source itself still sees its own past (silencing = outgoing only)
                full_past = np.concatenate([Zr[:, tau - l] for l in range(1, L + 1)], -1)
                zs = f(np.concatenate([full_past, Ui[te][:, tau - L]], -1))
                znew[:, zero_src * P:(zero_src + 1) * P] = zs[:, zero_src * P:(zero_src + 1) * P]
            Zr[:, tau] = znew
        return Zr

    Zr_ref = rollout()
    rates = lambda Zr: [np.maximum(Zr[..., r * P:(r + 1) * P] @ pcs[r][1].T + pcs[r][0], 0) for r in range(R)]
    base = rates(Zr_ref)
    res["fit"] = [r2v(base[r][:, L:].reshape(-1, base[r].shape[-1]), d["clean"][r][te][:, L:].reshape(-1, base[r].shape[-1]))
                  for r in range(R)]
    sil = {}
    for s in range(R):
        fpath = os.path.join(SYNTH, f"{data}_silence{s}.npz")
        if not os.path.exists(fpath):
            continue
        z = np.load(fpath)
        pr = rates(rollout(s))
        for t in range(R):
            if t == s:
                continue
            dt_ = (z[f"clean_{t}"][te] - d["clean"][t][te])[:, L:].ravel()
            dp = (pr[t] - base[t])[:, L:].ravel()
            if (dt_ ** 2).sum() > 0:
                sil[f"silence{s}->r{t}"] = float((dp * dt_).sum() / (dt_ * dt_).sum())
    res["silence"] = sil
    return res


if __name__ == "__main__":
    ds = sys.argv[1:] or ["evmotor", "mrnn_comm", "mrnn_chain", "mrnn_nocomm", "mrnn_common",
                          "self_chain", "self_nocomm", "self_common"]
    out = {}
    for data in ds:
        r = run(data); out[data] = r
        print(f"{data:12s} fit {np.round(r['fit'], 2)}  eff_cos {r['eff_cos']}  false {r['eff_false_share']:.2f}  "
              f"silence {({k: round(v, 2) for k, v in r['silence'].items()})}\n    effectome "
              f"{({k: round(v, 3) for k, v in r['effectome'].items()})}", flush=True)
    json.dump(out, open(os.path.join(RUNS, "baselines_clean.json" if os.environ.get("BASELINE_CLEAN") else "baselines.json"), "w"), indent=1)
