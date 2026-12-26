"""Score MR-gnODE fits on IRCB-26 datasets with IRCB's own evaluator (src/evaluation), and apply the frozen Occam
procedure (K restarts of messages-only vs messages + closed-loop shared input; keep shared only if its mean test
-ELBO is lower by z > 1.5 Welch standard errors; else messages).

Prediction file per run (runs/<run>/preds_<v>.h5), every ordered area pair reported as a pathway:
  v = "m":  pathway = the channel code m_t (formed from the source state at t; received D bins later) with
            timing "emitted", plus each pathway's map into the target's dynamics (U_out weights x channel sign)
            for the dynamic effectome.
  v = "e":  pathway = the channel's effect on the target's latent state at t (U_out m_{t-D}), timing "received".
  python ircb_eval.py cts_dm_1 [delayed_memory ...]   -> runs/ircb_eval_<task>.json + printed summary
"""
import os, sys, json, glob
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from paths import RUNS
from perturb_eval import load_run
from ircb_convert import IRCB, FOLDERS, DATA
from occam_select import per_trial

Z = 1.5
ARMS = ("closed_sh0", "closedsc_sh2")
PREFIX, NSEED = "*", 99


def ircb():
    sys.path.insert(0, IRCB)
    from src.evaluation.predictions import save_predictions
    from src.evaluation.evaluate import evaluate_file, EvalOptions
    return save_predictions, evaluate_file, EvalOptions


def predict(rd, d, bs=64):
    from train import dev, pack
    m, held_in, _ = load_run(rd, d); m.eval()
    te = d["meta"]["splits"]["test"]
    obs = torch.tensor(pack(d)[0][te], device=dev); inp = torch.zeros(d["inp"][te].shape, device=dev)
    Y, M, E = [], [], []
    with torch.no_grad():
        for i in range(0, len(obs), bs):
            o = m(obs[i:i + bs], inp[i:i + bs], held_in, sample=False, return_states=True)
            Y.append(m.rate(o["y"]).cpu().numpy()); M.append(o["m"].cpu().numpy()); E.append(o["e"].cpu().numpy())
    W = (m.U_out.w * m.comm_signs[:, None, None]).detach().cpu().numpy()        # [C, k, d]
    pairs = list(zip(m.src.tolist(), m.tgt.tolist()))
    return np.concatenate(Y), np.concatenate(M), np.concatenate(E), W, pairs


def score_run(rd, d, task):
    save_predictions, evaluate_file, EvalOptions = ircb()
    areas, ns = d["meta"]["regions"], [o.shape[-1] for o in d["obs"]]
    Y, M, E, W, pairs = predict(rd, d)
    act = {a: Y[:, :, r, :ns[r]] for r, a in enumerate(areas)}
    truth = os.path.join(DATA, FOLDERS[task], "test.h5")
    res = {}
    for v in ("m", "e"):
        pw = {(areas[s], areas[t]): (M if v == "m" else E)[:, :, c] for c, (s, t) in enumerate(pairs)}
        kw = dict(pathway_weights={(areas[s], areas[t]): W[c].T for c, (s, t) in enumerate(pairs)}) if v == "m" else {}
        f = save_predictions(os.path.join(rd, f"preds_{v}.h5"), act, pathways=pw,
                             timing="emitted" if v == "m" else "received", **kw)
        sc = evaluate_file(truth, f, EvalOptions(content_tests=True))
        res[v] = {f"{s.name}|{s.metric}": float(s.value) for s in sc}
    return res


def main(tasks):
    for task in tasks:
        d = synth.load(f"ircb_{task}")
        out = {}
        for arm in ARMS:
            for rd in sorted(glob.glob(os.path.join(RUNS, f"{PREFIX}_ircb_{task}_{arm}_s*"))):
                if not os.path.exists(os.path.join(rd, "metrics.json")) or int(rd.rsplit("_s", 1)[1]) >= NSEED:
                    continue
                cache = os.path.join(rd, "ircb_scores.json")
                if os.path.exists(cache):
                    r = json.load(open(cache))
                else:
                    r = dict(scores=score_run(rd, d, task), nelbo=float(per_trial(rd, d).mean()))
                    json.dump(r, open(cache, "w"), indent=1)
                out.setdefault(arm, {})[os.path.basename(rd)] = r
                print(f"{task} {os.path.basename(rd)} -ELBO {r['nelbo']:.1f}", flush=True)
        if all(len(out.get(a, {})) >= 2 for a in ARMS):
            a, b = (np.array([r["nelbo"] for r in out[x].values()]) for x in ARMS)
            se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            z = (a.mean() - b.mean()) / se
            pick = ARMS[1] if z > Z else ARMS[0]
            best = min(out[pick], key=lambda k: out[pick][k]["nelbo"])          # FROZEN_RULE v2: lowest test -ELBO restart
            out["occam"] = dict(d_elbo=float(a.mean() - b.mean()), se=float(se), z=float(z), pick=pick,
                                n=[len(a), len(b)], best_run=best, best_scores=out[pick][best]["scores"])
            print(f"{task}: rule v2 reports {best}")
            print(f"{task}: shared better by {a.mean() - b.mean():+.2f} +- {se:.2f} nats/trial (z {z:+.2f}) -> {pick}")
            keys = sorted({k for r in out[pick].values() for k in r["scores"]["m"]})
            for v in ("m", "e"):
                for k in keys:
                    if any(w in k for w in ("effectome", "communication", "r2", "lag", "decision", "stimulus")):
                        vals = [r["scores"][v].get(k, np.nan) for r in out[pick].values()]
                        print(f"  [{v}] {k:55s} {np.nanmean(vals):+.3f}  {[round(x, 3) for x in vals]}")
        tag = ("" if PREFIX == "*" else "_" + PREFIX) + ("" if NSEED >= 99 else f"_n{NSEED}")
        json.dump(out, open(os.path.join(RUNS, f"ircb_eval_{task}{ARMS[0][len('closed_sh0'):]}{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    args = sys.argv[1:]
    PREFIX, NSEED = "*", 99
    if "--prefix" in args:            # e.g. --prefix ircb_v2 (the sweep grid name)
        i = args.index("--prefix"); PREFIX = args[i + 1]; del args[i:i + 2]
    if "--seeds" in args:             # only restarts s0 .. s(N-1)
        i = args.index("--seeds"); NSEED = int(args[i + 1]); del args[i:i + 2]
    if "--suffix" in args:            # e.g. --suffix _d128 -> arms closed_sh0_d128 / closedsc_sh2_d128
        i = args.index("--suffix"); suf = args[i + 1]; del args[i:i + 2]
        ARMS = tuple(x + suf for x in ARMS)
    main(args or ["cts_dm_1", "delayed_memory"])
