"""Amortisation-gap check: does the truth lose the ELBO only because the encoder cannot infer its inputs?

  python svi_check.py relay_n05 truthgtfrzo truthgt [--steps 400]

For each named fit (ceilings/<prefix>_<data>_inferred_s0), the per-trial posterior over inferred inputs is optimised
directly on the test trials (mean and log-variance per trial and bin, initialised at the encoder's output; dynamics,
prior and noise fixed). The ELBO is then compared with the amortised one (K samples).
"""
import os, sys, json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from train import pack, dev
from truth_class import CEIL, build
from model import ar1_kl, ar_coef
import math
from tie_eval import held_mask
torch.set_grad_enabled(True)               # tie_eval disables it at import

K = 8


class Free(nn.Module):
    def __init__(self, inf, mu, lv):
        super().__init__()
        self.prior = inf
        self.mu, self.lv = nn.Parameter(mu.clone()), nn.Parameter(lv.clone())
        self.idx, self.fixed = None, None

    def forward(self, vis, sample):
        if self.fixed is not None:                     # IWAE: evaluate the model at a given input sample
            z0 = self.fixed.new_zeros(self.fixed.shape[0])
            return self.fixed, z0, z0
        mu, lv = self.mu[self.idx], self.lv[self.idx].clamp(-8, 4)
        kl = ar1_kl(mu, lv, self.prior.pm, self.prior.plv, self.prior.tau_raw)
        return (mu + (0.5 * lv).exp() * torch.randn_like(mu) if sample else mu), kl, kl.new_zeros(kl.shape)


def elbo(m, obs, inp, held_in, idx, k=K):
    ent = obs.shape[1] * obs.shape[2] * obs.shape[3]
    out = []
    for _ in range(k):
        o = m(obs, inp, held_in, sample=True)
        out.append(m.nll(o["y"], obs).mean((1, 2, 3)) + o["kl"] / ent)
    return torch.stack(out).mean(0)


def ar1_logp(u, pm, plv, tau_raw):
    """log density of the AR(1) prior (stationary start), summed over time and dims; constants included."""
    a = ar_coef(tau_raw)
    lvs = plv + torch.log1p(-a * a)
    d = u - pm
    l0 = -0.5 * (math.log(2 * math.pi) + plv + d[..., :1, :] ** 2 / plv.exp())
    lt = -0.5 * (math.log(2 * math.pi) + lvs + (d[..., 1:, :] - a * d[..., :-1, :]) ** 2 / lvs.exp())
    return l0.sum((-1, -2)) + lt.sum((-1, -2))


@torch.no_grad()
def iwae(m, obs, inp, held_in, K=64):
    """importance-weighted bound with the (refined) posterior as proposal -> per-entry loss, comparable to elbo()."""
    ent = obs.shape[1] * obs.shape[2] * obs.shape[3]
    q, pr = m.inf, m.inf.prior
    mu, lv = q.mu, q.lv.clamp(-8, 4)
    lw = []
    for _ in range(K):
        u = mu + (0.5 * lv).exp() * torch.randn_like(mu)
        logq = (-0.5 * (math.log(2 * math.pi) + lv + (u - mu) ** 2 / lv.exp())).sum((-1, -2))
        logp = ar1_logp(u, pr.pm, pr.plv, pr.tau_raw)
        q.fixed = u
        o = m(obs, inp, held_in, sample=True)
        q.fixed = None
        lw.append(-m.nll(o["y"], obs).sum((1, 2, 3)) + logp - logq)
    lw = torch.stack(lw)
    return (-(torch.logsumexp(lw, 0) - math.log(K)) / ent).cpu().numpy()


def main():
    data, prefixes = sys.argv[1], [p for p in sys.argv[2:] if not p.startswith("--") and not p.isdigit()]
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 400
    d = synth.load(data)
    te = d["meta"]["splits"]["test"]
    obs_np, _ = pack(d)
    obs = torch.tensor(obs_np[te], device=dev); inp = torch.zeros(len(te), *d["inp"].shape[1:], device=dev)
    held_in = held_mask(d, torch.tensor(obs_np[:1], device=dev))
    res = {}
    for pre in prefixes:
        rd = os.path.join(CEIL, f"{pre}_{data}_inferred_s0")
        m = build(data, d, False, 20).to(dev)
        m.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=dev)); m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            a0 = elbo(m, obs, inp, held_in, None).cpu().numpy()
            vis = (obs * held_in[None, None]).reshape(len(te), obs.shape[1], -1)
            z = m.inf.out(m.inf.rnn(vis)[0]); kk = m.inf.k
            mu, lv = z[..., :kk], z[..., kk:].clamp(-8, 4)
        enc = m.inf
        m.inf = Free(enc, mu, lv).to(dev)
        opt = torch.optim.Adam([m.inf.mu, m.inf.lv], 1e-2)
        for s in range(steps):
            m.inf.idx = slice(None)
            l = elbo(m, obs, inp, held_in, None, k=1).mean()
            opt.zero_grad(); l.backward(); opt.step()
            if s % 100 == 0:
                print(f"{pre} step {s} elbo {l.item():.5f}", flush=True)
        with torch.no_grad():
            a1 = elbo(m, obs, inp, held_in, None).cpu().numpy()
        m.inf.idx = slice(None)
        a2 = iwae(m, obs, inp, held_in)
        r = json.load(open(os.path.join(rd, "result.json")))
        res[pre] = dict(amortised=a0, refined=a1, iwae=a2, reliance=r["reliance"])
        print(f"{pre:14s} IWAE(K=64) loss {a2.mean():.5f}", flush=True)
        print(f"{pre:14s} reliance {r['reliance']:.2f}  amortised {a0.mean():.5f}  per-trial-optimised {a1.mean():.5f}", flush=True)
    ent = obs.shape[1] * obs.shape[2] * obs.shape[3]
    if len(prefixes) == 2:
        a, b = prefixes
        for k in ("amortised", "refined", "iwae"):
            dd = (res[a][k] - res[b][k]) * ent
            print(f"{k:10s}: {a} - {b} = {dd.mean():+.1f} +- {dd.std(ddof=1) / np.sqrt(len(dd)):.1f} nats/trial (loss; >0: {a} worse)")
    json.dump({p: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for p, r in res.items()},
              open(os.path.join(CEIL, f"svi_{data}.json"), "w"))



def plot(data="relay_n05", a="truthgtfrzo", b="truthgt"):
    """the truth's deficit vs the drifted refit as inference is made tighter."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    J = json.load(open(os.path.join(CEIL, f"svi_{data}.json")))
    ent = 200 * 2 * 256
    ks = [("amortised", "amortised encoder\n(training objective)"), ("refined", "posterior optimised\nper trial"),
          ("iwae", "importance-weighted\n(K = 64)")]
    m, se = [], []
    for k, _ in ks:
        dd = (np.array(J[a][k]) - np.array(J[b][k])) * ent
        m.append(dd.mean()); se.append(dd.std(ddof=1) / np.sqrt(len(dd)))
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.bar(range(3), m, yerr=se, color="#2a6fb0", width=0.55, capsize=0)
    for i, v in enumerate(m):
        ax.text(i, v + 15, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in ks], fontsize=8.5)
    ax.set_ylabel("truth's deficit, nats / trial\n(true dynamics vs drifted refit)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"IRCB relay ({data}): the true, fully communicating network\nloses to a refit "
                 f"with reliance {J[b]['reliance']:.2f}, by less as inference gets tighter", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(CEIL, f"svi_{data}.png"), dpi=150)
    print("saved", os.path.join(CEIL, f"svi_{data}.png"))


if __name__ == "__main__":
    plot(sys.argv[2]) if sys.argv[1] == "--plot" else main()
