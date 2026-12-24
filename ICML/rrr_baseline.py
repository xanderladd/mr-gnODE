"""Reduced-rank regression baseline (2026-12-24), as in MR-LFADS (Liu et al., App. A.2, Eqs. 16-19):
per target area i, ridge-regress its activity at t on all source areas' activity at t - d (concatenated),
then reduce each source block to rank r by projecting onto the top-r right singular vectors of that block's
fitted contribution X_j W_ridge,j. No own dynamics, no inputs (as in the paper). alpha and r (shared by all
sources of a target) are chosen on held-out training trials (last 10%); d = the dataset's message delay (paper
Exp. 3 gives the true delay) or, on the toy nets, chosen in {1, 2, 3}. No bagging (the paper averages 87 bags).

  python rrr_baseline.py ircb cts_dm_1 [...]   -> official IRCB evaluator; runs/rrr_ircb_<task>.json
      activity = intercept + sum of rank-r contributions; pathway j->i = X_j(t) W_rrr,j in target space,
      timing "emitted" (dynamic effectome not scored: RRR has no dynamics to carry it)
  python rrr_baseline.py toy [mrnn_common ...]  -> runs/rrr_toy.json
      per pair: test R^2 lost when the source is dropped (refit), vs 20 trial-shuffles of that source;
      reliance = test R^2 from sources alone (RRR has nothing else)
"""
import os, sys, json
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import synth

ALPHAS, RANKS, SIG, NPERM = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), (1, 2, 4, 8, 16, 32, 64), 2.0, 20


def fit_rrr(Xs, Y, alpha, r):
    """Xs: list of [n, p_j] source blocks, Y: [n, q]. Returns (mean_x list, mean_y, list of W_rrr,j)."""
    mx = [x.mean(0) for x in Xs]; my = Y.mean(0)
    X = np.concatenate([x - m for x, m in zip(Xs, mx)], 1); B = Y - my
    W = np.linalg.solve(X.T @ X + alpha * len(X) * np.eye(X.shape[1]), X.T @ B)
    out, o = [], 0
    for x, m in zip(Xs, mx):
        Wj = W[o:o + x.shape[1]]; o += x.shape[1]
        _, _, vt = np.linalg.svd((x - m) @ Wj, full_matrices=False)
        V = vt[:r].T
        out.append(Wj @ V @ V.T)
    return mx, my, out


def predict(model, Xs):
    mx, my, Ws = model
    parts = [(x - m) @ W for x, m, W in zip(Xs, mx, Ws)]
    return my + sum(parts), parts


def r2(P, Y):
    return 1 - ((P - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()


def select(Xtr, Ytr, Xva, Yva):
    best = (-np.inf, None)
    for a in ALPHAS:
        for r in RANKS:
            s = r2(predict(fit_rrr(Xtr, Ytr, a, r), Xva)[0], Yva)
            if s > best[0]:
                best = (s, (a, r))
    return best[1]


def flat(z):
    return z.reshape(-1, z.shape[-1])


# ---------------------------------------------------------------- IRCB (official evaluator)
def ircb(task):
    from ircb_baselines import mods
    from ircb_convert import DATA, FOLDERS
    eio, layouts, save_predictions, evaluate_file, EvalOptions = mods()
    D = max(0, int(synth.load(f"ircb_{task}")["meta"]["message_delay"]))
    trh, _ = eio.load_h5(os.path.join(DATA, FOLDERS[task], "train.h5"))
    tp = os.path.join(DATA, FOLDERS[task], "test.h5"); teh, _ = eio.load_h5(tp)
    areas = eio.area_names(teh)
    tr = {a: np.asarray(trh[f"area-{a}"], np.float64) for a in areas}
    te = {a: np.asarray(teh[f"area-{a}"], np.float64) for a in areas}
    n = len(next(iter(tr.values()))); va = np.arange(n) >= int(0.9 * n)
    T = te[areas[0]].shape[1]
    act, pw, hp = {}, {}, {}
    for t in areas:
        srcs = [s for s in areas if s != t]
        lag = lambda x: x[:, :T - D] if D else x                      # source at t - D
        tgt = lambda x: x[:, D:]
        Xa = [lag(tr[s]) for s in srcs]; Ya = tgt(tr[t])
        a, r = select([flat(x[~va]) for x in Xa], flat(Ya[~va]), [flat(x[va]) for x in Xa], flat(Ya[va]))
        model = fit_rrr([flat(x) for x in Xa], flat(Ya), a, r)
        hp[t] = dict(alpha=a, rank=r)
        # test: predict target at every t >= D; pad the first D bins with the train mean
        P, parts = predict(model, [flat(lag(te[s])) for s in srcs])
        B, q = te[t].shape[0], te[t].shape[2]
        full = np.repeat(model[1][None, None], T, 1).repeat(B, 0)
        full[:, D:] = P.reshape(B, T - D, q); act[t] = full.astype(np.float32)
        for s, (mx, W) in zip(srcs, zip(model[0], model[2])):          # emitted at t: X_s(t) W  (received D later)
            pw[(s, t)] = (flat(te[s] - mx) @ W).reshape(B, T, q).astype(np.float32)
    f = save_predictions(os.path.join(RUNS, f"rrr_ircb_{task}.h5"), act, pathways=pw, timing="emitted")
    sc = {f"{s.name}|{s.metric}": float(s.value) for s in evaluate_file(tp, f, EvalOptions())}
    keys = ["all|activity r2", "communication|communication fidelity", "communication|communication specificity",
            "communication|norm effectome", "communication|norm effectome pearson"]
    print(f"{task:15s} RRR (delay {D}) " + "  ".join(f"{k.split('|')[1]} {sc.get(k, np.nan):+.3f}" for k in keys),
          " hp", hp, flush=True)
    json.dump(dict(scores=sc, hp=hp, delay=D), open(os.path.join(RUNS, f"rrr_ircb_{task}.json"), "w"), indent=1)
    return sc


# ---------------------------------------------------------------- toy nets
def toy(name, rng):
    d = synth.load(name); m = d["meta"]
    tr, te = np.array(m["splits"]["train"]), np.array(m["splits"]["test"])
    X = [gaussian_filter1d(o.astype(np.float64), SIG, axis=1) if m["likelihood"] == "poisson" else o.astype(np.float64)
         for o in d["obs"]]
    R, T = len(X), X[0].shape[1]
    ntr = len(tr); trn, val = tr[: int(0.9 * ntr)], tr[int(0.9 * ntr):]
    graph = {tuple(e) for e in m["graph"]}
    pairs, rel = [], []
    for t in range(R):
        others = [s for s in range(R) if s != t]
        best = (-np.inf, None)
        for D in (1, 2, 3):
            Xs = [X[s][:, :T - D] for s in others]; Y = X[t][:, D:]
            hpar = select([flat(x[trn]) for x in Xs], flat(Y[trn]), [flat(x[val]) for x in Xs], flat(Y[val]))
            s_ = r2(predict(fit_rrr([flat(x[trn]) for x in Xs], flat(Y[trn]), *hpar), [flat(x[val]) for x in Xs])[0],
                    flat(Y[val]))
            if s_ > best[0]:
                best = (s_, (D, hpar))
        D, (a, r) = best[1]
        Y = X[t][:, D:]
        blk = {s: X[s][:, :T - D] for s in others}

        def score(srcs, shuffle=None):
            Xs = [blk[s][rng.permutation(len(blk[s]))] if s == shuffle else blk[s] for s in srcs]
            mdl = fit_rrr([flat(x[tr]) for x in Xs], flat(Y[tr]), a, r)
            return r2(predict(mdl, [flat(x[te]) for x in Xs])[0], flat(Y[te]))

        full = score(others)
        rel.append(dict(target=t, delay=D, alpha=a, rank=r, r2_full=full))
        for s in others:
            rest = [q for q in others if q != s]
            drop = score(rest) if rest else 0.0
            dr2 = full - drop
            null = np.array([score(others, shuffle=s) - drop for _ in range(NPERM)])
            pairs.append(dict(src=s, tgt=t, true=(s, t) in graph, dr2=dr2, null_q95=float(np.quantile(null, .95)),
                              p=float((1 + (null >= dr2).sum()) / (NPERM + 1))))
    return dict(pairs=pairs, reliance=rel, mean_r2_from_sources=float(np.mean([x["r2_full"] for x in rel])))


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "ircb":
        for t in args or ["cts_dm_1", "cts_ctxt_dm_1", "cts_dly_go", "cts_dms", "delayed_memory"]:
            ircb(t)
    else:
        rng = np.random.default_rng(0); out = {}
        for n in args or ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm", "relay_n05"]:
            r = out[n] = toy(n, rng)
            sig = [p for p in r["pairs"] if p["p"] <= 0.05]
            print(f"{n:12s} RRR  R2 from sources {r['mean_r2_from_sources']:+.3f}  significant: "
                  f"{sum(p['true'] for p in sig)} true, {sum(not p['true'] for p in sig)} false of "
                  f"{sum(p['true'] for p in r['pairs'])} true / {sum(not p['true'] for p in r['pairs'])} absent", flush=True)
            for p in r["pairs"]:
                print(f"    {p['src']}->{p['tgt']} {'TRUE ' if p['true'] else 'absent'} dR2 {p['dr2']:+.4f}  "
                      f"shuffle q95 {p['null_q95']:+.4f}  p {p['p']:.3f}", flush=True)
            json.dump(out, open(os.path.join(RUNS, f"rrr_toy{os.environ.get('TAG', '')}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
