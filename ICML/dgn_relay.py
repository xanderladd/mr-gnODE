"""IRCB-26 Relay-Decision DGN (MR-LFADS benchmark family) -> our synthetic format, with its weights known.

  python dgn_relay.py [--ckpt PATH] [--trials 1024]

The DGN is the RELEASED IRCB-26 network (2 x 256-unit tanh RNNCells, hidden noise 1e-3, exponential evidence
smoothed sigma 1). Its weights are not distributed and IRCB's release config, retrained here (dgn/gen_dgn.py, seeds
0 and 42), does not learn the decision (accuracy <= 0.66; the released D decodes it at 0.93-0.95). Its weights are
instead recovered from the released test.h5 (near-noiseless hidden states + true inputs + messages): atanh(h_t) is
linear in [input_t, h_{t-1}, 1] for a tanh RNNCell, so one ridge regression per area recovers it (`recover`; one-step
R^2 0.9999 with residual sd 1.0e-3 = the DGN's hidden noise; free-run R^2 0.9998 on held-out trials). We then record
fresh trials with those weights:
  relay_n<k>.npz           obs = hidden states + N(0, sd^2) (sd = 0.01 ~ the IRCB release, which has none; 0.05),
                           clean = hidden states, inp = evidence into R only, comm 0->1 = the R->D message p_to_d
  relay_g<k>.npz           --dist normal: Gaussian evidence (prior-matched control), same weights
  relay_z<k>.npz           --hnoise 0: the same network without its hidden noise (misspecification control)
  relay_n<k>_silence0.npz  same trials and hidden noise with the R->D message zeroed (evaluation only)
Regions: 0 = R (relay), 1 = D (decision). Graph: R->D. The message equals the evidence by construction (the DGN is
trained to copy it), so R carries no private variance of its own: the IRCB case of "comm" without an instrument.
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import SYNTH
import synth

CKPT = "D:/mr-gnODE/ICML/dgn/relay_release_weights.npz"
RELEASE = "D:/mr-gnODE/ICML/data/ircb/ircb_relay_decision_gaussian/test.h5"
NOISES = {"n01": 0.01, "n05": 0.05}


def recover(path=RELEASE, out=CKPT, n_fit=80):
    """ridge-regress the released DGN's weights from its test.h5 (first n_fit trials; the rest check them)."""
    import h5py
    f = h5py.File(path, "r")
    R, D, m, x = [f[k][:].astype(np.float64) for k in ("area-R", "area-D", "message-r-to-d", "truth-inp")]
    B, T, n = R.shape

    def fit(H, U):
        Hp = np.concatenate([np.zeros((B, 1, n)), H[:, :-1]], 1)
        X = np.concatenate([U, Hp, np.ones((B, T, 1))], -1)[:n_fit].reshape(-1, U.shape[-1] + n + 1)
        Y = np.arctanh(np.clip(H, -0.999999, 0.999999))[:n_fit].reshape(-1, n)
        return np.linalg.solve(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ Y)
    WR, WD = fit(R, x), fit(D, m)
    X = np.concatenate([R, np.ones((B, T, 1))], -1)[:n_fit].reshape(-1, n + 1)
    Wm = np.linalg.lstsq(X, m[:n_fit].reshape(-1, 2), rcond=None)[0]
    np.savez(out, WR=WR, WD=WD, Wm=Wm)
    return out


def load_weights(path=CKPT):
    if path.endswith(".ckpt"):                                  # a DGN we trained ourselves with IRCB's code
        sd = torch.load(path, map_location="cpu")["state_dict"]
        w = {}
        for a, pre in (("P", "P_area"), ("D", "D_area")):
            w[a] = {k: sd[f"{pre}.rnn.model.{k}"] for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")}
            w[a]["out_w"], w[a]["out_b"] = sd[f"{pre}.output.model.linear0.weight"], sd[f"{pre}.output.model.linear0.bias"]
        return w
    if not os.path.exists(path):
        recover(out=path)
    z = np.load(path)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    w = {}
    for a, W in (("P", z["WR"]), ("D", z["WD"])):
        w[a] = dict(weight_ih=t(W[:2].T), weight_hh=t(W[2:-1].T), bias_ih=t(W[-1]), bias_hh=torch.zeros(W.shape[1]))
    w["P"]["out_w"], w["P"]["out_b"] = t(z["Wm"][:-1].T), t(z["Wm"][-1])
    return w


def run(w, inp, silence=False, noise=1e-3, seed=0):
    P, D = nn.RNNCell(2, 256), nn.RNNCell(2, 256)
    for cell, a in ((P, "P"), (D, "D")):
        for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(cell, k).data.copy_(w[a][k])
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor(inp, dtype=torch.float32)
    B, T, _ = x.shape
    hp, hd = torch.zeros(B, 256), torch.zeros(B, 256)
    HP, HD, M = [], [], []
    with torch.no_grad():
        for t in range(T):
            hp = P(x[:, t], hp)
            m = hp @ w["P"]["out_w"].T + w["P"]["out_b"]
            hp = hp + noise * torch.randn(hp.shape, generator=g)
            hd = D(m * (0.0 if silence else 1.0), hd)
            hd = hd + noise * torch.randn(hd.shape, generator=g)
            HP.append(hp); HD.append(hd); M.append(m)
    return torch.stack(HP, 1).numpy(), torch.stack(HD, 1).numpy(), torch.stack(M, 1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--trials", type=int, default=1024)
    ap.add_argument("--dist", default="exponential", choices=["exponential", "normal"],
                    help="evidence distribution (normal: IRCB mesg_dist normal, N(0,1)*3 -- a Gaussian-prior-matched control)")
    ap.add_argument("--hnoise", type=float, default=1e-3, help="the DGN's hidden-state noise (0: deterministic control)")
    a = ap.parse_args()
    w = load_weights(a.ckpt)
    rng = np.random.default_rng(0)
    if a.dist == "exponential":
        ev = rng.exponential(3.0, size=(a.trials, 200, 2)) - 3.0              # IRCB LatentDecision, mesg_dist exponential
    else:
        ev = rng.normal(size=(a.trials, 200, 2)) * 3.0
    ev = gaussian_filter1d(ev, sigma=1, axis=1).astype(np.float32)
    hp, hd, m = run(w, ev, noise=a.hnoise)
    hp0, hd0, _ = run(w, ev, silence=True, noise=a.hnoise)
    print("state sd R %.3f D %.3f | message~evidence corr %s | silencing changes D by %.1f%% of its variance" % (
        hp.std(), hd.std(), [round(float(np.corrcoef(m[..., i].ravel(), ev[..., i].ravel())[0, 1]), 4) for i in range(2)],
        100 * ((hd0 - hd) ** 2).mean() / hd.var()))
    inp = np.zeros((a.trials, 200, 2, 2), np.float32); inp[:, :, 0] = ev
    for tag, sd in NOISES.items():
        tag = tag if a.dist == "exponential" else "g" + tag[1:]
        tag = tag if a.hnoise > 0 else "z" + tag[1:]
        r = np.random.default_rng(1)
        obs = [hp + sd * r.standard_normal(hp.shape), hd + sd * r.standard_normal(hd.shape)]
        meta = dict(likelihood="gaussian", regions=["R", "D"], graph=[[0, 1]], bin_s=None, noise=sd, evidence=a.dist, hidden_noise=a.hnoise,
                    source=a.ckpt, note="IRCB-26 Relay-Decision DGN (release config) re-recorded; message = evidence")
        synth.save(f"relay_{tag}", obs, [hp, hd], inp, {"0->1": m}, meta)
        np.savez_compressed(os.path.join(SYNTH, f"relay_{tag}_silence0.npz"), clean_0=hp0, clean_1=hd0)


if __name__ == "__main__":
    main()
