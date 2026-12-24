"""Information budget of a trained MR-gnODE on test trials: spike NLL and inferred-input KL (nats/trial), per region,
with messages on vs cut. Does a shared input that absorbs communication pay more or fewer nats than the message route?
  python nats_budget.py RUN [RUN ...]
"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from paths import RUNS
from perturb_eval import load_run
from ceil_score import pack


def budget(rd, bs=256):
    from train import dev
    cfg = json.load(open(os.path.join(rd, "config.json")))
    d = synth.load(cfg["data"]); m, held_in, _ = load_run(rd, d); m.eval()
    te = d["meta"]["splits"]["test"]
    obs = torch.tensor(pack(d)[0][te], device=dev); inp = torch.zeros(d["inp"][te].shape, device=dev)
    nll, klu, kl0 = 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(obs), bs):
            o = m(obs[i:i + bs], inp[i:i + bs], held_in, sample=False)
            nll += float((m._nll(o["y"], obs[i:i + bs]) * m.obs_mask[None, None]).sum())
            klu += o["kl_u"].sum(0).cpu().numpy(); kl0 += o["kl"].sum(0).cpu().numpy()
    n = len(obs)
    return dict(run=os.path.basename(rd), nll=nll / n, kl_u=(klu / n).round(1).tolist(), kl_u_tot=float(klu.sum() / n),
                kl_ic=float(kl0.sum() / n), elbo_loss=(nll + klu.sum() + kl0.sum()) / n)


if __name__ == "__main__":
    for r in sys.argv[1:]:
        b = budget(os.path.join(RUNS, r))
        print(f"{b['run']:42s} nll {b['nll']:9.1f} kl_u {b['kl_u_tot']:6.1f} {b['kl_u']} ic {b['kl_ic']:5.1f} | -ELBO {b['elbo_loss']:9.1f} nats/trial")
