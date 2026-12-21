"""Phase diagram of a price-conditioned (--yoto) fit: evaluate the SAME model at a grid of information prices
(log10 beta_u for inferred inputs, log10 beta_m for messages) on test trials.

Per price:
  fit[r]          R^2 of predicted vs GT rates, all neurons
  cosmooth        NLL of held-out neurons (data-only)
  elbo            unweighted negative ELBO per observed entry: NLL(all) + (KL_h0 + KL_u + message nats)/entries (data-only)
  forecast        NLL (all neurons, all regions) over the 10 bins after a cut, inferred inputs after the cut replaced
                  by the prior's prediction, cuts at 20/30/40 bins (data-only; causal encoders only)
  u_nats[r]       inferred-input information per bin, per region
  msg_nats[c]     message information per bin, per channel
  reliance        target-region R^2 lost when all channels are zeroed (GT targets)
  eff_var[c]      per-channel effect variance on its target; eff_cos = cosine with the GT adjacency
  silence         gain of in-silico vs GT silencing (when GT silence files exist)
Writes phase.json into the run dir.

  python phase_eval.py "step4_*_yoto*" [--n 9]
"""
import os, sys, json, glob, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, SYNTH
import synth
from train import pack, predict, dev, r2
from perturb_eval import load_run


def evaluate_price(m, held_in, d, te, obs, inp, clean, pert, kl_norm, graph):
    out = {}
    with torch.no_grad():
        o = m(obs, inp, held_in, sample=False, return_states=True)
        y = o["y"]
        hout = m.obs_mask - held_in
        out["cosmooth"] = float(m.loss(y, obs, hout))
        nll_all = float(m.loss(y, obs))
        kl0 = float(o["kl"].sum(1).mean()) if "kl" in o else 0.0
        klu = o["kl_u"].mean(0) if "kl_u" in o else torch.zeros(m.R, device=dev)          # [R] nats/trial
        msg = o["msg_nats"].mean(0) if "msg_nats" in o else torch.zeros(m.C, device=dev)   # [C]
        T = obs.shape[1]
        out["elbo"] = nll_all + (kl0 + float(klu.sum()) + float(msg.sum())) / kl_norm
        out["u_nats"] = (klu / T).tolist()
        out["msg_nats"] = (msg / T).tolist()
        E = o["e"]                                                                        # [B,T,C,d]
        ev = E.var((0, 1)).sum(-1)                                                        # [C]
        out["eff_var"] = ev.tolist()
        gt = torch.tensor([1.0 if [m.src[c].item(), m.tgt[c].item()] in graph else 0.0 for c in range(m.C)], device=dev)
        out["eff_cos"] = float((ev * gt).sum() / (ev.norm() * gt.norm() + 1e-12)) if gt.sum() > 0 else float("nan")
        out["eff_false_share"] = float((ev * (1 - gt)).sum() / (ev.sum() + 1e-12))
        # forecasting
        fc = []
        for cut in (20, 30, 40):
            if cut + 10 > T:
                continue
            m.u_cut = cut
            yf = m(obs, inp, held_in, sample=False)["y"]
            m.u_cut = None
            fc.append(float(m.loss(yf[:, cut + 1:cut + 11], obs[:, cut + 1:cut + 11])))
        out["forecast"] = float(np.mean(fc))
    base = predict(m, obs, inp, held_in)
    tg = sorted({t for _, t in graph}) or [r for r in range(m.R) if r > 0]
    out["fit"] = [r2(base[:, :, r], clean[:, :, r], m.obs_mask[r].cpu().numpy()) for r in range(m.R)]
    if m.use_comm:
        ab = predict(m, obs, inp, held_in, torch.zeros(m.C, device=dev))
        out["reliance"] = float(np.mean([out["fit"][r] - r2(ab[:, :, r], clean[:, :, r], m.obs_mask[r].cpu().numpy())
                                         for r in tg]))
        sil = {}
        for s, cp in pert.items():
            cm = torch.ones(m.C, device=dev); cm[m.src == s] = 0
            p = predict(m, obs, inp, held_in, cm)
            for t in range(m.R):
                if t == s:
                    continue
                dp, dt_ = (p - base)[:, :, t].ravel(), (cp - clean)[:, :, t].ravel()
                if (dt_ * dt_).sum() > 0:
                    sil[f"{s}->{t}"] = float((dp * dt_).sum() / (dt_ * dt_).sum())
        out["silence"] = sil
    else:
        out["reliance"] = 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--n_samp", type=int, default=3)
    a = ap.parse_args()
    rds = [rd for p in a.patterns for rd in sorted(glob.glob(os.path.join(RUNS, p)))
           if os.path.exists(os.path.join(rd, "metrics.json"))]
    t0 = time.time()
    for i, rd in enumerate(rds):
        cfg = json.load(open(os.path.join(rd, "config.json")))
        d = synth.load(cfg["data"])
        te = d["meta"]["splits"]["test"]
        obs_np, clean_np = pack(d)
        obs = torch.tensor(obs_np[te], device=dev)
        inp = torch.tensor(d["inp"][te], device=dev)
        if cfg.get("no_task_inp"):
            inp = torch.zeros_like(inp)
        pert = {}
        for s in range(len(d["obs"])):
            f = os.path.join(SYNTH, f"{cfg['data']}_silence{s}.npz")
            if os.path.exists(f):
                z = np.load(f)
                pert[s] = np.stack([z[f"clean_{k}"][te] for k in range(len(d["obs"]))], 2)
        m, held_in, _ = load_run(rd, d)
        m.n_samp = a.n_samp
        kl_norm = obs.shape[1] * sum(o.shape[-1] for o in d["obs"])
        graph = [list(g) for g in d["meta"].get("graph", [])]
        lbu = [float(x) for x in cfg["lbu"].split(",")]
        lbm = [float(x) for x in cfg["lbm"].split(",")]
        gu, gm = np.linspace(*lbu, a.n), np.linspace(*lbm, a.n)
        grid = []
        for bu in gu:
            for bm in gm:
                lp = torch.tensor([bu, bm], device=dev, dtype=torch.float32)
                lo, hi = torch.tensor([lbu[0], lbm[0]], device=dev), torch.tensor([lbu[1], lbm[1]], device=dev)
                m.price_default = 2 * (lp - lo) / (hi - lo) - 1
                r = evaluate_price(m, held_in, d, te, obs, inp, clean_np[te], pert, kl_norm, graph)
                r.update(lbu=float(bu), lbm=float(bm))
                grid.append(r)
        json.dump(dict(grid=grid, lbu=gu.tolist(), lbm=gm.tolist(), graph=graph, data=cfg["data"],
                       no_comm=cfg["no_comm"]), open(os.path.join(rd, "phase.json"), "w"))
        el = time.time() - t0
        print(f"[{i + 1}/{len(rds)}] {os.path.basename(rd)} | elapsed {el / 60:.1f}m ETA {el / (i + 1) * (len(rds) - i - 1) / 60:.1f}m",
              flush=True)


if __name__ == "__main__":
    main()
