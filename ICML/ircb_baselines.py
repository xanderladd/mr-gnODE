"""Model-free floors for IRCB communication scores (2026-12-24). Every ordered area pair gets a 'message' that needs
no model of communication:
  srcpc   top-k principal components of the SOURCE area's true activity (k = 4 = our comm_dim), emitted timing:
          what any model that copies the source state gets for free (fidelity floor; effectome then reflects
          only source variance, the same for all targets of a source)
  noise   white noise (sanity: fidelity ~0)
Activity = the truth (reconstruction scores are not the point here).
  python ircb_baselines.py cts_dm_1 [...]  -> runs/ircb_baseline_<task>.json + printed comm / effectome scores
Also prints, for each scored MR-gnODE run, its norm effectome (L2 of the message per pair) on true vs absent pairs.
"""
import os, sys, json, glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
from ircb_convert import IRCB, FOLDERS, DATA

K = 4
KEYS = ["communication|communication fidelity", "communication|communication specificity",
        "communication|norm effectome", "communication|norm effectome pearson"]


def mods():
    sys.path.insert(0, IRCB)
    from src.evaluation import io as eio, layouts
    from src.evaluation.predictions import save_predictions
    from src.evaluation.evaluate import evaluate_file, EvalOptions
    return eio, layouts, save_predictions, evaluate_file, EvalOptions


def true_pairs(task):
    eio, layouts, *_ = mods()
    truth, attrs = eio.load_h5(os.path.join(DATA, FOLDERS[task], "test.h5"))
    key = layouts.message_keys(truth)[0]
    return {(p.source, p.target) for p in layouts.message_pathways(key, truth, attrs)}, truth, eio


def baseline(task, seed=0):
    eio, layouts, save_predictions, evaluate_file, EvalOptions = mods()
    tp = os.path.join(DATA, FOLDERS[task], "test.h5")
    truth, _ = eio.load_h5(tp)
    areas = eio.area_names(truth)
    act = {a: np.asarray(truth[f"area-{a}"], np.float32) for a in areas}
    pcs = {}
    for a, x in act.items():
        X = x.reshape(-1, x.shape[-1]); X = X - X.mean(0)
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        pcs[a] = (X @ vt[:K].T).reshape(x.shape[0], x.shape[1], K)
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("srcpc", "noise"):
        pw = {(s, t): (pcs[s] if name == "srcpc" else rng.standard_normal(pcs[s].shape).astype(np.float32))
              for s in areas for t in areas if s != t}
        f = save_predictions(os.path.join(RUNS, f"ircb_baseline_{task}_{name}.h5"), act, pathways=pw, timing="emitted")
        sc = {f"{s.name}|{s.metric}": float(s.value) for s in evaluate_file(tp, f, EvalOptions())}
        out[name] = sc
        print(f"{task} {name:6s} " + "  ".join(f"{k.split('|')[1]} {sc.get(k, np.nan):+.3f}" for k in KEYS), flush=True)
    json.dump(out, open(os.path.join(RUNS, f"ircb_baseline_{task}.json"), "w"), indent=1)
    return out


def model_effectome(task):
    """per run: mean L2 norm of the predicted message on true vs absent pairs (from preds_m.h5)."""
    tp, _, eio = true_pairs(task)
    for rd in sorted(glob.glob(os.path.join(RUNS, f"ircb*_ircb_{task}_*_s*"))):
        f = os.path.join(rd, "preds_m.h5")
        if not os.path.exists(f):
            continue
        p, _ = eio.load_h5(f)
        nrm = {}
        for k in p:
            if k.startswith("pathway-"):
                s, _, t = k[len("pathway-"):].partition("-to-")
                nrm[(s, t)] = float(np.sqrt((np.asarray(p[k]) ** 2).sum()))
        on = [v for k, v in nrm.items() if k in tp]; off = [v for k, v in nrm.items() if k not in tp]
        print(f"  {os.path.basename(rd):45s} message norm: true pairs {np.mean(on):8.1f}  absent {np.mean(off):8.1f}  "
              f"ratio absent/true {np.mean(off) / np.mean(on):.2f}  min true {min(on):.1f} max absent {max(off):.1f}")


if __name__ == "__main__":
    for t in sys.argv[1:] or ["cts_dm_1"]:
        baseline(t)
        model_effectome(t)
