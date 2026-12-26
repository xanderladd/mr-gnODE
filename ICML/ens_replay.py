"""Does input compensation bias our reliance low? Re-score the ensemble with inputs REPLAYED.

Standard reliance (ceil_score.score): cut all channels and re-run the model, so the closed-loop input encoder, which sees
the model's own state, can push the inputs to make up for the missing messages. The true network's reliance (frozen truth,
known inputs) has no such compensation. Here: record every step's input on the intact pass, replay it on the cut pass
(model.u_fix), both with posterior means (sample=False). Same R^2-on-clean definition as ceil_score.

For each ensemble net: the best-test-ELBO restart of each arm (FROZEN_RULE v2), plus which arm the rule kept.
  python ens_replay.py            -> runs/ens128_replay.json, printed table
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import synth
from train import pack, dev, r2
from perturb_eval import load_run
from ens import NETS
from ens_eval import truth

ARMS = ("closed_lag2_sh0_h128", "closedsc_lag2_sh2_h128")


@torch.no_grad()
def reliance(m, obs, inp, held_in, clean, nobs, tg):
    m.u_rec = []
    base = m.rate(m(obs, inp, held_in, sample=False)["y"]).cpu().numpy()
    rec = m.u_rec; m.u_rec = None
    cm = torch.zeros(m.C, device=dev)
    re_ = m.rate(m(obs, inp, held_in, cmask=cm, sample=False)["y"]).cpu().numpy()          # inputs re-inferred
    m.u_fix = rec
    rp = m.rate(m(obs, inp, held_in, cmask=cm, sample=False)["y"]).cpu().numpy()           # inputs replayed
    m.u_fix = None
    mk = lambda r: (np.arange(clean.shape[-1]) < nobs[r]).astype(float)
    f = lambda p: np.mean([r2(base[:, :, r], clean[:, :, r], mk(r)) - r2(p[:, :, r], clean[:, :, r], mk(r)) for r in tg])
    return float(f(re_)), float(f(rp))


def main():
    out = {}
    ev = json.load(open(os.path.join(RUNS, "ens128_eval.json")))["nets"]
    for n in NETS:
        d = synth.load(n)
        te = d["meta"]["splits"]["test"]
        obs_np, clean_np = pack(d)
        obs = torch.tensor(obs_np[te], device=dev); inp = torch.zeros_like(torch.tensor(d["inp"][te], device=dev))
        clean = clean_np[te]; nobs = [o.shape[-1] for o in d["obs"]]
        graph = d["meta"].get("graph", [])
        tg = sorted({t for _, t in graph}) or list(range(len(nobs)))
        row = dict(truth=truth(n), pick=ev[n]["occam"]["pick"])
        for arm in ARMS:
            nel = []
            for s in range(5):
                f = os.path.join(RUNS, f"ens128_{n}_{arm}_s{s}", "test_nelbo.json")
                nel.append(json.load(open(f))["nelbo"] if os.path.exists(f) else np.inf)
            s = int(np.argmin(nel))
            rd = os.path.join(RUNS, f"ens128_{n}_{arm}_s{s}")
            m, held_in, _ = load_run(rd, d)
            row[arm] = dict(zip(("reinferred", "replayed"), reliance(m, obs, inp, held_in, clean, nobs, tg)), seed=s)
        k = ARMS[1] if row["pick"] == "shared" else ARMS[0]
        row["ours_reinferred"], row["ours_replayed"] = row[k]["reinferred"], row[k]["replayed"]
        out[n] = row
        print(f"{n:20s} truth {row['truth']:.2f}  pick {row['pick']:8s}  reinferred {row['ours_reinferred']:+.2f}  "
              f"replayed {row['ours_replayed']:+.2f}   | msgs arm {row[ARMS[0]]['reinferred']:+.2f}/{row[ARMS[0]]['replayed']:+.2f}"
              f"  shared arm {row[ARMS[1]]['reinferred']:+.2f}/{row[ARMS[1]]['replayed']:+.2f}", flush=True)
    json.dump(out, open(os.path.join(RUNS, "ens128_replay.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
