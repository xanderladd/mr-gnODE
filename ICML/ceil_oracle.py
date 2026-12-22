"""Identifiability ceilings, part 2: supervised oracles. A bidirectional GRU is TRAINED ON THE GROUND TRUTH
(the answer key) from the same held-in neurons MR-gnODE sees, so its test R^2 is the most that these observations
can say about each quantity, whatever the model:
  rates[r]           GT rates of region r (all neurons) from all regions' held-in data (+ known inputs if known)
  input_all[r]       GT external input of region r from all regions' data (inputs withheld)
  input_own[r]       same from region r's own data only (what a per-region input encoder sees)
  drive              the hidden common drive (mrnn_common)
Metrics match train.py (r2 for rates, variance-weighted R^2 for inputs).  -> ceilings/oracle.json
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from train import pack, r2, dev
from truth_class import CEIL

DATA = ["evmotor", "mrnn_chain", "mrnn_comm", "mrnn_common", "mrnn_nocomm"]


def held_in_mask(d, heldout=0.2):
    rng = np.random.default_rng(1234)
    R, nmax = len(d["obs"]), max(o.shape[-1] for o in d["obs"])
    h = np.zeros((R, nmax), np.float32)
    for r, o in enumerate(d["obs"]):
        h[r, :o.shape[-1]] = 1
        h[r, rng.choice(o.shape[-1], int(round(heldout * o.shape[-1])), replace=False)] = 0
    return h


def fit_oracle(X, Y, sp, steps=1500, hidden=128, seed=0):
    """X [N,T,p], Y [N,T,q] numpy; returns test predictions (best val checkpoint)."""
    torch.manual_seed(seed)
    net = nn.GRU(X.shape[-1], hidden, batch_first=True, bidirectional=True).to(dev)
    head = nn.Linear(2 * hidden, Y.shape[-1]).to(dev)
    ps = list(net.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(ps, 2e-3)
    Xt, Yt = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)
    mu, sd = Yt[sp["train"]].mean((0, 1)), Yt[sp["train"]].std((0, 1)) + 1e-6
    Yn = (Yt - mu) / sd
    tr, va, te = (torch.tensor(sp[k], device=dev) for k in ("train", "val", "test"))
    f = lambda idx: head(net(Xt[idx])[0])
    best, state = 1e9, None
    for s in range(steps):
        idx = tr[torch.randint(len(tr), (256,), device=dev)]
        l = ((f(idx) - Yn[idx]) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        if s % 50 == 49:
            with torch.no_grad():
                v = float(((f(va) - Yn[va]) ** 2).mean())
            if v < best:
                best, state = v, [p.detach().clone() for p in ps]
    with torch.no_grad():
        for p, q in zip(ps, state):
            p.copy_(q)
        return (f(te) * sd + mu).cpu().numpy()


def vw_r2(P, Y):
    return float(1 - ((P - Y) ** 2).sum() / ((Y - Y.mean((0, 1), keepdims=True)) ** 2).sum())


def main():
    out, t0 = {}, time.time()
    for i, name in enumerate(DATA):
        d = synth.load(name); sp = d["meta"]["splits"]; te = sp["test"]
        obs, clean = pack(d)
        N, T, R, nmax = obs.shape
        vis = obs * held_in_mask(d)[None, None]
        allx = vis.reshape(N, T, -1)
        pois = d["meta"]["likelihood"] == "poisson"
        if pois:   # smooth-free: the GRU sees raw counts; targets are log rates
            tgt = np.log(clean + 1e-4).reshape(N, T, -1)
        else:
            tgt = clean.reshape(N, T, -1)
        res = {}
        for cond in ("known", "inferred"):
            X = np.concatenate([allx, d["inp"].reshape(N, T, -1)], -1) if cond == "known" else allx
            P = fit_oracle(X, tgt, sp).reshape(len(te), T, R, nmax)
            P = np.exp(P) if pois else P
            res[f"rates_{cond}"] = [r2(P[:, :, r], clean[te, :, r], (np.arange(nmax) < d["obs"][r].shape[-1]).astype(float))
                                    for r in range(R)]
        ia, io = {}, {}
        for r in range(R):
            Y = d["inp"][:, :, r]
            if np.abs(Y).sum() == 0:
                continue
            ia[r] = vw_r2(fit_oracle(allx, Y, sp), Y[te])
            io[r] = vw_r2(fit_oracle(vis[:, :, r], Y, sp), Y[te])
        res["input_all"], res["input_own"] = ia, io
        if "drive" in d:
            res["drive_all"] = vw_r2(fit_oracle(allx, d["drive"], sp), d["drive"][te])
            res["drive_own"] = {r: vw_r2(fit_oracle(vis[:, :, r], d["drive"], sp), d["drive"][te]) for r in range(R)}
        out[name] = res
        el = time.time() - t0
        print(f"[{i + 1}/{len(DATA)}] {name}: {json.dumps(res)} | {el / 60:.1f}m ETA {el / (i + 1) * (len(DATA) - i - 1) / 60:.0f}m",
              flush=True)
        os.makedirs(CEIL, exist_ok=True)
        json.dump(out, open(os.path.join(CEIL, "oracle.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
