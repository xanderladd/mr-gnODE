"""Random-network ensemble (2026-12-24): new held-out toy RNNs for the frozen Occam procedure and every baseline.
Each ensemble seed draws new connectivity (mrnn_params seed) and its own generator settings, shared by the 4 variants
of that seed: recurrent gain g ~ U(0.8, 1.0), communication gain ~ U(1.5, 3.0), common-drive timescale ~ logU(20, 300) ms.
Nets: mrnn_ens<seed>_{common,nocomm,chain,comm}. Nothing here was used to design the procedure.

  python ens.py gen            -> data/synth/mrnn_ens*.npz (+ ens_params.json)
  python ens.py names          -> print the net names
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import SYNTH

SEEDS = [21, 22, 23, 24, 25]
VARIANTS = ["common", "nocomm", "chain", "comm"]
NETS = [f"mrnn_ens{s}_{v}" for s in SEEDS for v in VARIANTS]


def params(seed):
    r = np.random.default_rng(1000 + seed)
    return dict(g=float(r.uniform(0.8, 1.0)), comm_gain=float(r.uniform(1.5, 3.0)),
                drive_tau=float(np.exp(r.uniform(np.log(20), np.log(300)))))


def gen():
    import synth
    allp = {}
    for s in SEEDS:
        p = allp[s] = params(s)
        for v in VARIANTS:
            nm = f"ens{s}_{v}"
            if os.path.exists(os.path.join(SYNTH, f"mrnn_{nm}.npz")):
                continue
            print(f"seed {s} {v} {p}", flush=True)
            synth.make_mrnn(v, seed=s, name=nm, **p)
    json.dump(allp, open(os.path.join(SYNTH, "ens_params.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen()
    else:
        print(" ".join(NETS))
