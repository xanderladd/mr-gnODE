"""One scorer for every model that has communication channels (MR-gnODE runs and the true-model-class ceilings),
so a measure and its ceiling are always computed the same way. Everything is measured in RATE space (the
observable), which is invariant to how a model parameterises its latents, so models with different latent
coordinates are scored on equal terms ("equivalence-class" scores).

  fit[r]        variance-weighted R^2 of predicted vs GT rates (all neurons, test trials)
  reliance      mean over GT target regions of the R^2 lost when all channels are cut
  silence       gain of in-silico vs GT silencing per source -> target: <dp, dt> / <dt, dt>
  eff[c]        rate-space direct effect of channel c: variance (over trials and time) of the change of its target's
                rates when only c is cut (the mean change, e.g. a removed bias, is not counted)
  eff_cos       cosine of eff with the GT adjacency; eff_false = share of eff on channels absent from the GT graph
  msg_rec[s->t] CV ridge R^2 of the GT message decoded from the model's own s->t channel signal
"""
import os
import numpy as np
import torch
from paths import SYNTH
from train import r2, ridge_cv_r2, pack


def gt_pieces(d, name):
    """test-trial GT rates, GT silencing rates per source, graph, GT messages."""
    te = d["meta"]["splits"]["test"]
    _, clean = pack(d)
    R = len(d["obs"])
    pert = {}
    for s in range(R):
        f = os.path.join(SYNTH, f"{name}_silence{s}.npz")
        if os.path.exists(f):
            z = np.load(f)
            pert[s] = np.stack([z[f"clean_{k}"][te] if f"clean_{k}" in z.files else clean[te, :, k] for k in range(R)], 2)
    graph = [tuple(g) for g in d["meta"].get("graph", [])]
    msgs = {k: v[te] for k, v in d["gt_comm"].items()}
    nobs = [o.shape[-1] for o in d["obs"]]
    return clean[te], pert, graph, msgs, nobs


def score(pred, chan_sig, src, tgt, d, name):
    """pred(cmask [C] tensor or None) -> rates [B,T,R,nmax] numpy (test trials); chan_sig() -> [B,T,C,k] numpy
    (each channel's signal, for message recovery) or None; src, tgt: channel endpoints (lists)."""
    clean, pert, graph, msgs, nobs = gt_pieces(d, name)
    R, C = len(nobs), len(src)
    masks = [np.arange(clean.shape[-1]) < n for n in nobs]
    base = pred(None)
    out = dict(fit=[r2(base[:, :, r], clean[:, :, r], masks[r].astype(float)) for r in range(R)])
    tg = sorted({t for _, t in graph}) or list(range(R))
    ab = pred(torch.zeros(C))
    out["reliance"] = float(np.mean([out["fit"][r] - r2(ab[:, :, r], clean[:, :, r], masks[r].astype(float)) for r in tg]))
    sil = {}
    for s, cp in pert.items():
        cm = torch.ones(C); cm[[c for c in range(C) if src[c] == s]] = 0
        p = pred(cm)
        for t in range(R):
            if t == s:
                continue
            dp, dt_ = (p - base)[:, :, t][..., masks[t]].ravel(), (cp - clean)[:, :, t][..., masks[t]].ravel()
            if (dt_ * dt_).sum() > 0:
                sil[f"{s}->{t}"] = float((dp * dt_).sum() / (dt_ * dt_).sum())
    out["silence"] = sil
    eff = []
    for c in range(C):
        cm = torch.ones(C); cm[c] = 0
        dp = (pred(cm) - base)[:, :, tgt[c]][..., masks[tgt[c]]]
        dp = dp - dp.mean((0, 1), keepdims=True)        # a constant offset (a cut channel's bias) is not communication
        eff.append(float((dp ** 2).mean()))
    eff = np.array(eff)
    gt = np.array([1.0 if (src[c], tgt[c]) in graph else 0.0 for c in range(C)])
    out["eff"] = eff.tolist()
    out["eff_cos"] = float(eff @ gt / (np.linalg.norm(eff) * np.linalg.norm(gt) + 1e-12)) if gt.sum() else float("nan")
    out["eff_false"] = float(eff @ (1 - gt) / (eff.sum() + 1e-12))
    E = chan_sig() if chan_sig is not None else None
    if E is not None:
        rec = {}
        for k, Y in msgs.items():
            s, t = map(int, k.split("->"))
            c = [i for i in range(C) if src[i] == s and tgt[i] == t][0]
            rec[k] = ridge_cv_r2(E[:, :Y.shape[1], c], Y)
        out["msg_rec"] = rec
    return out


def score_mrgnode(m, held_in, d, name, inp_known=True, bs=512):
    """score a trained MR-gnODE (perturb_eval.load_run) on test trials."""
    from train import predict, dev
    te = d["meta"]["splits"]["test"]
    obs_np, _ = pack(d)
    obs = torch.tensor(obs_np[te], device=dev)
    inp = torch.tensor(d["inp"][te], device=dev)
    if not inp_known:
        inp = torch.zeros_like(inp)
    pred = lambda cm: predict(m, obs, inp, held_in, None if cm is None else cm.to(dev))

    def sig():
        with torch.no_grad():
            return torch.cat([m(obs[i:i + bs], inp[i:i + bs], held_in, sample=False, return_states=True)["e"]
                              for i in range(0, len(obs), bs)]).cpu().numpy()
    return score(pred, sig, m.src.tolist(), m.tgt.tolist(), d, name)
