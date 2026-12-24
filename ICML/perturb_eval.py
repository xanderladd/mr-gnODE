"""In-silico silencing vs ground-truth silencing (synthetic analogue of the Chen ALM photoinhibition test).

GT: rerun the simulator with the same random draws but region s's outgoing messages zeroed (synth.py silence:<v>:<s>).
Model: zero every channel leaving s (the experimenter does not know the graph), same test trials, same encoder input.
Per target region t != s, on test trials:
  dR2    R^2 of the predicted rate change (pert - base) vs the true change (variance-weighted over entries)
  gain   regression slope of predicted on true change (1 = right size; <1 = model under-predicts the effect)
Writes perturb.json into each run dir and prints a table.

  python perturb_eval.py "step2_mrnn_chain_*" "step2_mrnn_comm_*"
"""
import os, sys, json, glob
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, SYNTH
import synth
from model import MRgnODE
from train import pack, predict, dev


def load_run(rd, d):
    a = json.load(open(os.path.join(rd, "config.json")))
    obs_dims = [o.shape[-1] for o in d["obs"]]
    m = MRgnODE(obs_dims, d["inp"].shape[-1], mode=a["mode"], d=a["d"], comm_dim=a["comm_dim"], hidden=a["hidden"],
                ic_bins=a["ic_bins"], likelihood=a["likelihood"], use_comm=not a["no_comm"], vi=bool(a["vi"]),
                msg=a.get("msg", "gated"), msg_ib=a.get("msg_ib", 0.0), tau_k=a.get("tau_k", 0.02),
                u_inf=a.get("u_inf", 0), u_enc=a.get("u_enc", "causal"), u_prior=a.get("u_prior", "iid"), u_tau=a.get("u_tau", 5.0), price_dim=2 if a.get("yoto") else 0, msg_prior=a.get("msg_prior", "unit"), msg_lag=a.get("msg_lag", 2), msg_delay=a.get("msg_delay", 0) if a.get("msg_delay", 0) > 0 else 0, u_shared=a.get("u_shared", 0), s_enc=a.get("s_enc", "open"), beta_s=a.get("beta_s", 1.0)).to(dev)
    sd = torch.load(os.path.join(rd, "model.pt"), map_location=dev)
    sd.setdefault("beta_s", m.beta_s)          # runs saved before beta_s became a buffer
    m.load_state_dict(sd)
    m.eval(); m.n_samp = a.get("n_samp", 10)
    rng = np.random.default_rng(1234)
    held_in = m.obs_mask.clone()
    for r, n in enumerate(obs_dims):
        ho = d["meta"].get("held_out_idx")
        held_in[r, ho[r] if ho else rng.choice(n, int(round(a["heldout"] * n)), replace=False)] = 0
    return m, held_in, a


def main(patterns):
    cache = {}
    rows = []
    for pat in patterns:
        for rd in sorted(glob.glob(os.path.join(RUNS, pat))):
            if not os.path.exists(os.path.join(rd, "metrics.json")):
                continue
            cfg = json.load(open(os.path.join(rd, "config.json")))
            data = cfg["data"]
            if data not in cache:
                d = synth.load(data)
                te = d["meta"]["splits"]["test"]
                obs, clean = pack(d)
                pert = {}
                for s in range(3):
                    f = os.path.join(SYNTH, f"{data}_silence{s}.npz")
                    if os.path.exists(f):
                        z = np.load(f)
                        pert[s] = np.stack([z[f"clean_{i}"][te] for i in range(3)], 2)
                cache[data] = (d, torch.tensor(obs[te], device=dev), torch.tensor(d["inp"][te], device=dev),
                               clean[te], pert)
            d, obs, inp, clean, pert = cache[data]
            m, held_in, a = load_run(rd, d)
            if a.get("no_task_inp"):
                inp = torch.zeros_like(inp)
            base = predict(m, obs, inp, held_in)
            res = {}
            for s, cp in pert.items():
                cm = torch.ones(m.C, device=dev)
                if m.use_comm:
                    cm[m.src == s] = 0
                p = predict(m, obs, inp, held_in, cm)
                for t in range(3):
                    if t == s:
                        continue
                    dp, dt_ = (p - base)[:, :, t].ravel(), (cp - clean)[:, :, t].ravel()
                    res[f"silence{s}->r{t}"] = dict(
                        dR2=float(1 - ((dp - dt_) ** 2).sum() / ((dt_ - dt_.mean()) ** 2).sum()),
                        gain=float((dp * dt_).sum() / (dt_ * dt_).sum()),
                        true_mag=float(np.abs(dt_).mean()), pred_mag=float(np.abs(dp).mean()))
            json.dump(res, open(os.path.join(rd, "perturb.json"), "w"), indent=1)
            rows.append((os.path.basename(rd), res))
            print(os.path.basename(rd), " ".join(f"{k}: R2 {v['dR2']:.2f} g {v['gain']:.2f}" for k, v in res.items()),
                  flush=True)
    return rows


if __name__ == "__main__":
    main(sys.argv[1:] or ["step2_mrnn_chain_*", "step2_mrnn_comm_*"])
