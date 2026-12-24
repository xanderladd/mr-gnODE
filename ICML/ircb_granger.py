"""Linear Granger baseline for the IRCB graph (2026-12-24): per target area, ridge-regress its next state on its own
recent past and every other area's state at the message delay; a pair's score = test R^2 lost when that source's
columns are dropped (refit). Fit on train trials, scored on test trials. AUC / Pearson vs the true graph.
  python ircb_granger.py cts_dm_1 [...]
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from paths import RUNS
from ircb_cut import summarize

KS, KT, LAM = 8, 16, 1e-2      # source PCs, own PCs, ridge


def pcs(x, k, tr):
    X = x[tr].reshape(-1, x.shape[-1]); mu = X.mean(0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    return (x - mu) @ vt[:k].T


def ridge_r2(Ftr, Ytr, Fte, Yte):
    mf, my = Ftr.mean(0), Ytr.mean(0)
    A, B = Ftr - mf, Ytr - my
    W = np.linalg.solve(A.T @ A + LAM * len(A) * np.eye(A.shape[1]), A.T @ B)
    P = (Fte - mf) @ W + my
    return 1 - ((P - Yte) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum()


def granger(task):
    d = synth.load(f"ircb_{task}")
    sp, D = d["meta"]["splits"], max(1, int(d["meta"]["message_delay"]))
    tr, te = np.array(sp["train"]), np.array(sp["test"])
    X = [o.astype(np.float64) for o in d["obs"]]
    R, T = len(X), X[0].shape[1]
    own = [np.concatenate([pcs(x, KT, tr)[:, D - l - 1:T - l - 1] for l in range(min(2, D))], -1) for x in X]   # lags 1..2
    src = [pcs(x, KS, tr)[:, :T - D] for x in X]                                                         # lag D
    rows, rows_c = [], []
    for t in range(R):
        Y = X[t][:, D:]
        feats = {s: src[s] for s in range(R) if s != t}
        def r2_of(keep):
            F = np.concatenate([own[t]] + [feats[s] for s in keep], -1)
            f = lambda idx: (F[idx].reshape(-1, F.shape[-1]), Y[idx].reshape(-1, Y.shape[-1]))
            return ridge_r2(*f(tr), *f(te))
        full = r2_of(list(feats))
        # contribution size: L2 over test of each source block's fitted term W_s x_s (cf. IRCB dynamic effectome)
        F = np.concatenate([own[t]] + [feats[s] for s in feats], -1)
        A, B = F[tr].reshape(-1, F.shape[-1]), Y[tr].reshape(-1, Y.shape[-1])
        mf = A.mean(0); A = A - mf
        W = np.linalg.solve(A.T @ A + LAM * len(A) * np.eye(A.shape[1]), A.T @ (B - B.mean(0)))
        Fte = F[te].reshape(-1, F.shape[-1]) - mf
        o = own[t].shape[-1]
        for i, s in enumerate(feats):
            blk = slice(o + i * KS, o + (i + 1) * KS)
            rows.append((s, t, float(full - r2_of([q for q in feats if q != s]))))
            rows_c.append((s, t, float(np.sqrt(((Fte[:, blk] @ W[blk]) ** 2).sum()))))
    sm = summarize(rows, d["meta"]["graph"])
    print(f"{task} Granger (lag {D})  true {sm['true_mean']:.4f} (min {sm['true_min']:.4f})  absent {sm['absent_mean']:.4f} "
          f"(max {sm['absent_max']:.4f})  AUC {sm['auc']:.2f}  r {sm['pearson']:.2f}  p {sm['p_perm']:.3f}", flush=True)
    smc = summarize(rows_c, d["meta"]["graph"])
    print(f"{task} Granger contribution size  AUC {smc['auc']:.2f}  r {smc['pearson']:.2f}", flush=True)
    json.dump(dict(rows=rows, rows_contrib=rows_c, contrib=smc, **sm), open(os.path.join(RUNS, f"ircb_granger_{task}.json"), "w"), indent=1)
    return sm


if __name__ == "__main__":
    for t in sys.argv[1:] or ["cts_dm_1"]:
        granger(t)
