"""Linear Granger on the toy nets (2026-12-24): does a standard Granger test report false communication when areas
share an unobserved common drive (mrnn_common, graph empty)?

Per target area: ridge-regress its next-bin smoothed activity on its own past (top PCs, lags 1..2), optionally its own
known task input, and each other area's past (top PCs, lags 1..3). Fit on train trials, score on test trials.
  pair dR2   = test R^2 lost when that source is dropped (refit)
  null       = same dR2 with the source's trials shuffled (refit), NPERM times -> one-sided p
  reliance   = (R2_full - R2_own) / R2_full, the share of explained variance carried by all sources together
               (analogue of our model's reliance; truth 0, 0, 0.74, 0.89 for common, nocomm, chain, comm)
  python toy_granger.py [mrnn_common mrnn_nocomm mrnn_chain mrnn_comm relay_n05]
"""
import os, sys, json
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from paths import RUNS

KO, KS, LAM, SIG, NPERM = 8, 8, 1e-2, 2.0, 20
OWN_LAGS, SRC_LAGS = (1, 2), (1, 2, 3)


def pcs(x, k, tr):
    X = x[tr].reshape(-1, x.shape[-1]); mu = X.mean(0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    return (x - mu) @ vt[:k].T


def lagged(z, lags, L):
    T = z.shape[1]
    return np.concatenate([z[:, L - l:T - l] for l in lags], -1)


def ridge_r2(F, Y, tr, te):
    A, B = F[tr].reshape(-1, F.shape[-1]), Y[tr].reshape(-1, Y.shape[-1])
    mf, my = A.mean(0), B.mean(0)
    W = np.linalg.solve((A - mf).T @ (A - mf) + LAM * len(A) * np.eye(A.shape[1]), (A - mf).T @ (B - my))
    Ft, Yt = F[te].reshape(-1, F.shape[-1]), Y[te].reshape(-1, Y.shape[-1])
    P = (Ft - mf) @ W + my
    return 1 - ((P - Yt) ** 2).sum() / ((Yt - Yt.mean(0)) ** 2).sum()


def run(name, use_inp, rng):
    d = synth.load(name); m = d["meta"]
    tr, te = np.array(m["splits"]["train"]), np.array(m["splits"]["test"])
    pois = m["likelihood"] == "poisson"
    X = [gaussian_filter1d(o.astype(np.float64), SIG, axis=1) if pois else o.astype(np.float64) for o in d["obs"]]
    R, L = len(X), max(max(OWN_LAGS), max(SRC_LAGS))
    own = [lagged(pcs(x, KO, tr), OWN_LAGS, L) for x in X]
    src = [lagged(pcs(x, KS, tr), SRC_LAGS, L) for x in X]
    U = d["inp"].astype(np.float64)                                   # [B,T,R,n]: each area's own task input
    graph = {tuple(e) for e in m["graph"]}
    pairs, rel = [], []
    for t in range(R):
        Y = X[t][:, L:]
        others = [s for s in range(R) if s != t]
        inp = [lagged(U[:, :, t], (0, 1), L)] if use_inp else []      # the target's own known input (now and t-1)
        fit = lambda blocks: ridge_r2(np.concatenate([own[t]] + inp + blocks, -1), Y, tr, te)
        full, base = fit([src[s] for s in others]), fit([])
        rel.append(dict(target=t, r2_full=full, r2_own=base, reliance=(full - base) / full))
        for s in others:
            rest = [src[q] for q in others if q != s]
            dr2 = full - fit(rest)
            null = []
            for _ in range(NPERM):
                perm = rng.permutation(len(X[s]))
                null.append(fit(rest + [src[s][perm]]) - fit(rest))
            null = np.array(null)
            pairs.append(dict(src=s, tgt=t, true=(s, t) in graph, dr2=dr2, null_mean=float(null.mean()),
                              null_q95=float(np.quantile(null, .95)), p=float((1 + (null >= dr2).sum()) / (NPERM + 1))))
    return dict(pairs=pairs, reliance=rel, mean_reliance=float(np.mean([r["reliance"] for r in rel])))


def main():
    rng = np.random.default_rng(0)
    names = sys.argv[1:] or ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm", "relay_n05"]
    out = {}
    for n in names:
        out[n] = {}
        for use_inp in (False, True):
            if use_inp and not len(synth.load(n)["inp"]):
                continue
            k = "with_inputs" if use_inp else "no_inputs"
            r = out[n][k] = run(n, use_inp, rng)
            sig = [p for p in r["pairs"] if p["p"] <= 0.05]
            print(f"{n:12s} {k:11s} reliance {r['mean_reliance']:+.3f}  significant pairs (p<=.05): "
                  f"{len([p for p in sig if p['true']])} true, {len([p for p in sig if not p['true']])} false "
                  f"of {sum(p['true'] for p in r['pairs'])} true / {sum(not p['true'] for p in r['pairs'])} absent", flush=True)
            for p in r["pairs"]:
                print(f"    {p['src']}->{p['tgt']} {'TRUE ' if p['true'] else 'absent'} dR2 {p['dr2']:+.4f}  "
                      f"shuffle mean {p['null_mean']:+.4f} q95 {p['null_q95']:+.4f}  p {p['p']:.3f}", flush=True)
    json.dump(out, open(os.path.join(RUNS, "toy_granger.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
