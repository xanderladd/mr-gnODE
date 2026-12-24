"""Functional effectome on IRCB fits (2026-12-24): cut one channel at a time (same procedure as reliance in
ceil_score.score: forward with that channel's effect zeroed) and record the R^2 its TARGET area loses on test trials.
Compare true vs absent pairs: AUC, and Pearson of the cut-loss matrix with the true graph (vs permutation null).
  python ircb_cut.py cts_dm_1 [...]   -> runs/ircb_cut_<task>.json
"""
import os, sys, json, glob
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from paths import RUNS
from perturb_eval import load_run
from train import r2


def cut_losses(rd, d, bs=64):
    from train import dev, pack
    m, held_in, _ = load_run(rd, d); m.eval()
    te = d["meta"]["splits"]["test"]
    obs_np = pack(d)[0][te]
    obs = torch.tensor(obs_np, device=dev); inp = torch.zeros(d["inp"][te].shape, device=dev)
    ns = [o.shape[-1] for o in d["obs"]]

    def pred(cm):
        with torch.no_grad():
            return np.concatenate([m.rate(m(obs[i:i + bs], inp[i:i + bs], held_in, cmask=cm, sample=False)["y"]).cpu().numpy()
                                   for i in range(0, len(obs), bs)])
    fit = lambda y, r: r2(y[:, :, r], obs_np[:, :, r], (np.arange(obs_np.shape[-1]) < ns[r]).astype(float))
    base = pred(None)
    out = []
    for c, (s, t) in enumerate(zip(m.src.tolist(), m.tgt.tolist())):
        cm = torch.ones(m.C, device=dev); cm[c] = 0
        out.append((s, t, fit(base, t) - fit(pred(cm), t)))
    return out


def summarize(rows, graph, rng=np.random.default_rng(0)):
    g = {tuple(x) for x in graph}
    lab = np.array([(s, t) in g for s, t, _ in rows], float); v = np.array([x for *_, x in rows])
    auc = np.mean([(a > b) + 0.5 * (a == b) for a in v[lab == 1] for b in v[lab == 0]])
    pr = np.corrcoef(lab, v)[0, 1]
    null = [np.corrcoef(rng.permutation(lab), v)[0, 1] for _ in range(2000)]
    return dict(auc=float(auc), pearson=float(pr), p_perm=float(np.mean(np.array(null) >= pr)),
                true_mean=float(v[lab == 1].mean()), absent_mean=float(v[lab == 0].mean()),
                absent_max=float(v[lab == 0].max()), true_min=float(v[lab == 1].min()))


if __name__ == "__main__":
    for task in sys.argv[1:] or ["cts_dm_1"]:
        d = synth.load(f"ircb_{task}")
        res = {}
        for rd in sorted(glob.glob(os.path.join(RUNS, f"ircb*_ircb_{task}_*_s*"))):
            if not os.path.exists(os.path.join(rd, "metrics.json")):
                continue
            rows = cut_losses(rd, d)
            sm = summarize(rows, d["meta"]["graph"])
            res[os.path.basename(rd)] = dict(rows=rows, **sm)
            print(f"{os.path.basename(rd):45s} cut-loss true {sm['true_mean']:.3f} (min {sm['true_min']:.3f})  absent "
                  f"{sm['absent_mean']:.3f} (max {sm['absent_max']:.3f})  AUC {sm['auc']:.2f}  r {sm['pearson']:.2f} "
                  f"p {sm['p_perm']:.3f}", flush=True)
        json.dump(res, open(os.path.join(RUNS, f"ircb_cut_{task}.json"), "w"), indent=1)
