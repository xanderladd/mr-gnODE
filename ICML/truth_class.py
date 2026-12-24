"""Identifiability ceilings, part 1: fit the TRUE MODEL FAMILY of each generator to the same observations and score
it with ceil_score (structure: fit, reliance, silencing, effectome, message recovery). What this fit cannot recover
is not recoverable from these data by any method that does not know the answer.

The family is the generator's own equations with the graph left free:
  mrnn_*   3-region rate RNN (1 ms Euler, 10 sub-steps per bin, tau 10 ms, tanh), rank-2 links on ALL 6 ordered
           pairs, plus an inferred 2-D shared drive into every region (the common-drive variant's mechanism), so
           the fit itself has to choose between communication and common drive. Poisson readout as the generator.
  evmotor  two LSTMs (evidence, motor) with a 1-D message each way and the motor's position feedback.
Initial states: per-region encoder of the first ic_bins of held-in data (as MR-gnODE). Unknown signals (the shared
drive; the inputs under --inputs inferred) come from a bidirectional GRU over all regions' held-in data, Gaussian
per bin with a learned AR(1) prior; loss = negative ELBO (KL weight 1). Same held-out neurons as MR-gnODE.

  python truth_class.py mrnn_chain --inputs known --seed 0
"""
import os, sys, json, math, time, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import synth
from train import pack, dev
from model import GMLP, ar1_kl, ar_coef, TAU_MIN
from ceil_score import score

CEIL = os.path.join(os.path.dirname(RUNS), "ceilings")


class Inferred(nn.Module):
    """q(z_t | all regions' held-in data), bidirectional GRU; KL to a learned AR(1) prior."""
    def __init__(self, nin, k, hidden=128, tau=5.0):
        super().__init__()
        self.k = k
        self.rnn = nn.GRU(nin, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 2 * k)
        self.pm = nn.Parameter(torch.zeros(k)); self.plv = nn.Parameter(torch.zeros(k))
        self.tau_raw = nn.Parameter(torch.full((k,), math.log(math.expm1(tau - TAU_MIN))))

    def forward(self, vis, sample):
        z = self.out(self.rnn(vis)[0])
        mu, lv = z[..., :self.k], z[..., self.k:].clamp(-8, 4)
        kl = ar1_kl(mu, lv, self.pm, self.plv, self.tau_raw)          # [B]
        u = mu + (0.5 * lv).exp() * torch.randn_like(mu) if sample else mu
        lpq = ar1_logp(u, self.pm, self.plv, self.tau_raw) - lognorm(u, mu, lv).sum((-1, -2))
        return u, kl, lpq


LOG2PI = math.log(2 * math.pi)


def lognorm(x, m, lv):
    return -0.5 * (lv + (x - m) ** 2 / lv.exp() + LOG2PI)


def ar1_logp(u, pm, plv, tau_raw):
    """log density of u [B,T,k] under the stationary AR(1) prior (mean pm, log-var plv), summed -> [B]."""
    a = ar_coef(tau_raw)
    lvs = plv + torch.log1p(-a * a)
    return lognorm(u[:, :1], pm, plv).sum((-1, -2)) + lognorm(u[:, 1:], pm + a * (u[:, :-1] - pm), lvs).sum((-1, -2))


class ClosedLoop(nn.Module):
    """Closed-loop (state-feedback) posterior: q(u_t | data features_t, model state_{t-1}, controller memory).
    A bidirectional GRU summarises all regions' held-in data; a controller GRUCell also reads the generator's
    current state, so it can steer the inferred inputs to correct error the dynamics have accumulated (LFADS-style
    controller). Prior: the same learned AR(1); KL per step given the sampled previous input (single-sample)."""
    def __init__(self, nin, k, n_state, hidden=128, ch=128, tau=5.0):
        super().__init__()
        self.k = k
        self.rnn = nn.GRU(nin, hidden, batch_first=True, bidirectional=True)
        self.ctrl = nn.GRUCell(2 * hidden + n_state, ch)
        self.out = nn.Linear(ch, 2 * k)
        self.pm = nn.Parameter(torch.zeros(k)); self.plv = nn.Parameter(torch.zeros(k))
        self.tau_raw = nn.Parameter(torch.full((k,), math.log(math.expm1(tau - TAU_MIN))))
        self.ch = ch

    def start(self, vis):
        self.F = self.rnn(vis)[0]
        return vis.new_zeros(vis.shape[0], self.ch)

    def step(self, t, state, c, u_prev, sample):
        c = self.ctrl(torch.cat([self.F[:, t], state], -1), c)
        z = self.out(c)
        mu, lv = z[:, :self.k], z[:, self.k:].clamp(-8, 4)
        u = mu + (0.5 * lv).exp() * torch.randn_like(mu) if sample else mu
        if u_prev is None:
            pmu, plv = self.pm.expand_as(mu), self.plv.expand_as(mu)
        else:
            a = ar_coef(self.tau_raw)
            pmu, plv = self.pm + a * (u_prev - self.pm), (self.plv + torch.log1p(-a * a)).expand_as(mu)
        kl = 0.5 * (plv - lv + (lv.exp() + (mu - pmu) ** 2) / plv.exp() - 1).sum(-1)
        lpq = (lognorm(u, pmu, plv) - lognorm(u, mu, lv)).sum(-1)
        return u, c, kl, lpq


def pairs(R):
    p = [(s, t) for s in range(R) for t in range(R) if s != t]
    return [a for a, _ in p], [b for _, b in p]


class TrueMRNN(nn.Module):
    def __init__(self, R, nobs, u_dim, known, n=64, rank=2, sub=10, ic_bins=20, drive=2, mean_count=0.15):
        super().__init__()
        self.R, self.n, self.sub, self.ic, self.known, self.drive, self.u_dim = R, n, sub, ic_bins, known, drive, u_dim
        self.lik = "poisson"
        src, tgt = pairs(R); self.src, self.tgt, self.C = src, tgt, len(src)
        Tm = torch.zeros(R, self.C); Tm[tgt, torch.arange(self.C)] = 1.0
        self.register_buffer("Tmat", Tm)
        self.J = nn.Parameter(0.9 * torch.randn(R, n, n) / math.sqrt(n))
        self.Bin = nn.Parameter(0.3 * torch.randn(R, u_dim, n))
        self.Bz = nn.Parameter(0.3 * torch.randn(R, drive, n))
        self.V = nn.Parameter(torch.randn(self.C, n, rank) / math.sqrt(n))
        self.Uc = nn.Parameter(0.1 * torch.randn(self.C, rank, n))
        self.Cr = nn.Parameter(0.8 * torch.randn(R, n, nobs) / math.sqrt(n))
        self.b = nn.Parameter(torch.full((R, 1, nobs), math.log(mean_count / 0.01)))
        self.enc = GMLP(R, [ic_bins * nobs, 128, n])
        k = drive + (0 if known else R * u_dim)
        self.inf = Inferred(R * nobs, k) if k else None

    def forward(self, obs, inp, held_in, cmask=None, sample=False):
        B, T, R, nobs = obs.shape
        vis = obs * held_in[None, None]
        x = self.enc(vis[:, :self.ic].permute(2, 0, 1, 3).reshape(R, B, -1))           # [R,B,n]
        kl = obs.new_zeros(B)
        U = inp
        ext = 0.0
        if self.inf is not None:
            z, kl, _ = self.inf(vis.reshape(B, T, -1), sample)
            if not self.known:
                U = z[..., self.drive:].reshape(B, T, R, self.u_dim)
            if self.drive:
                ext = torch.einsum("btd,rdn->rbtn", z[..., :self.drive], self.Bz)
        ext = ext + torch.einsum("btru,run->rbtn", U, self.Bin)                       # [R,B,T,n]
        cm = (obs.new_ones(self.C) if cmask is None else cmask.to(obs))[:, None, None]
        src = self.src
        Xs, Es = [], []
        for t in range(T):
            acc, macc = 0.0, 0.0
            for _ in range(self.sub):
                phi = torch.tanh(x)
                mm = torch.bmm(phi[src], self.V) * cm                                 # [C,B,rank] messages
                cin = (self.Tmat @ torch.bmm(mm, self.Uc).reshape(self.C, -1)).reshape(R, B, self.n)
                x = x + 0.1 * (-x + torch.bmm(phi, self.J) + ext[:, :, t] + cin)
                acc = acc + x; macc = macc + mm
            Xs.append(acc / self.sub); Es.append(macc / self.sub)
        X = torch.stack(Xs, 2)                                                        # [R,B,T,n]
        y = torch.bmm(torch.tanh(X).reshape(R, B * T, self.n), self.Cr).reshape(R, B, T, nobs) + self.b[:, :, None]
        y = (y.clamp(-10, 6) + math.log(0.01)).permute(1, 2, 0, 3)                    # log expected counts [B,T,R,n]
        return dict(y=y, kl=kl, e=torch.stack(Es, 2).permute(1, 2, 0, 3))             # e [B,T,C,rank]

    def rate(self, y):
        return y.exp()

    def nll(self, y, obs):
        return y.exp() - obs * y


class TrueEvMotor(nn.Module):
    def __init__(self, nobs, u_dim, known, n=64, ic_bins=20):
        super().__init__()
        self.R, self.n, self.ic, self.known, self.u_dim = 2, n, ic_bins, known, u_dim
        self.lik = "gaussian"
        self.src, self.tgt = [0, 1], [1, 0]; self.C = 2
        self.ev = nn.LSTMCell(u_dim + 1, n)
        self.mo = nn.LSTMCell(1 + 2 + u_dim, n)
        self.comm = nn.Linear(n, 1); self.back = nn.Linear(n, 1); self.mo_out = nn.Linear(n, 2)
        self.enc = GMLP(2, [ic_bins * nobs, 128, 2 * n])                             # (h0, c0) per region
        self.inf = None if known else Inferred(2 * nobs, 2 * u_dim)
        self.obs_logvar = nn.Parameter(torch.full((2, nobs), -4.0))

    def forward(self, obs, inp, held_in, cmask=None, sample=False):
        B, T, R, nobs = obs.shape
        vis = obs * held_in[None, None]
        hc = self.enc(vis[:, :self.ic].permute(2, 0, 1, 3).reshape(R, B, -1))
        he, ce, hm, cmo = hc[0, :, :self.n], hc[0, :, self.n:], hc[1, :, :self.n], hc[1, :, self.n:]
        kl = obs.new_zeros(B)
        U = inp
        if self.inf is not None:
            z, kl, _ = self.inf(vis.reshape(B, T, -1), sample)
            U = z.reshape(B, T, 2, self.u_dim)
        cm = obs.new_ones(2) if cmask is None else cmask.to(obs)
        pos = obs.new_zeros(B, 2)
        back = obs.new_zeros(B, 1)
        H0, H1, Es = [], [], []
        for t in range(T):
            he, ce = self.ev(torch.cat([U[:, t, 0], back], -1), (he, ce))
            msg = self.comm(he) * cm[0]
            hm, cmo = self.mo(torch.cat([msg, pos, U[:, t, 1]], -1), (hm, cmo))
            back = self.back(hm) * cm[1]
            pos = pos + 0.1 * torch.tanh(self.mo_out(hm))
            H0.append(he); H1.append(hm); Es.append(torch.cat([msg, back], -1))
        y = torch.stack([torch.stack(H0, 1), torch.stack(H1, 1)], 2)                  # [B,T,2,n]
        return dict(y=y, kl=kl, e=torch.stack(Es, 1)[..., None])                      # e [B,T,C,1]

    def rate(self, y):
        return y

    def nll(self, y, obs):
        lv = self.obs_logvar[None, None]
        return 0.5 * (lv + (y - obs) ** 2 / lv.exp())


class TrueRelay(nn.Module):
    """IRCB-26 Relay-Decision family: R = RNNCell(evidence) -> 2-D linear message -> D = RNNCell; states observed
    with Gaussian noise; h0 = 0 (as in the DGN). Channel 1 (D -> R feedback) is absent in the GT (zero at gt start)."""
    def __init__(self, nobs, u_dim, known, n=256, noise=0.01, post="open", **_):
        super().__init__()
        self.R, self.n, self.known, self.u_dim, self.post = 2, n, known, u_dim, post
        self.lik = "gaussian"
        self.src, self.tgt = [0, 1], [1, 0]; self.C = 2
        self.P = nn.RNNCell(u_dim + 2, n)
        self.D = nn.RNNCell(2 + u_dim, n)
        self.comm = nn.Linear(n, 2); self.back = nn.Linear(n, 2)
        self.inf = None if known else (ClosedLoop(2 * nobs, 2 * u_dim, 2 * n) if post == "closed" else Inferred(2 * nobs, 2 * u_dim))
        self.obs_logvar = nn.Parameter(torch.full((2, nobs), 2 * math.log(noise)))

    def forward(self, obs, inp, held_in, cmask=None, sample=False):
        B, T, R, nobs = obs.shape
        vis = obs * held_in[None, None]
        kl, lpq = obs.new_zeros(B), obs.new_zeros(B)
        U = inp
        closed = self.inf is not None and self.post == "closed"
        if self.inf is not None and not closed:
            z, kl, lpq = self.inf(vis.reshape(B, T, -1), sample)
            U = z.reshape(B, T, 2, self.u_dim)
        if closed:
            c, u, Us = self.inf.start(vis.reshape(B, T, -1)), None, []
        cm = obs.new_ones(2) if cmask is None else cmask.to(obs)
        hp, hd = obs.new_zeros(B, self.n), obs.new_zeros(B, self.n)
        back = obs.new_zeros(B, 2)
        H0, H1, Es = [], [], []
        for t in range(T):
            if closed:
                u, c, klt, lpt = self.inf.step(t, torch.cat([hp, hd], -1), c, u, sample)
                kl, lpq = kl + klt, lpq + lpt
                Ut = u.view(B, 2, self.u_dim); Us.append(Ut)
            else:
                Ut = U[:, t]
            hp = self.P(torch.cat([Ut[:, 0], back], -1), hp)
            msg = self.comm(hp) * cm[0]
            hd = self.D(torch.cat([msg, Ut[:, 1]], -1), hd)
            back = self.back(hd) * cm[1]
            H0.append(hp); H1.append(hd); Es.append(torch.stack([msg, back], 1))
        y = torch.stack([torch.stack(H0, 1), torch.stack(H1, 1)], 2)                  # [B,T,2,n]
        return dict(y=y, kl=kl, lpq=lpq, e=torch.stack(Es, 1),                        # e [B,T,C,2]
                    u=torch.stack(Us, 1) if closed else U)

    def rate(self, y):
        return y

    def nll(self, y, obs):
        lv = self.obs_logvar[None, None]
        return 0.5 * (lv + (y - obs) ** 2 / lv.exp())


@torch.no_grad()
def init_gt(m, name):
    """start the family at the generator's true parameters (absent links and drives at their true value 0); the
    fit then only refines them on the data: estimation error without optimisation error. Encoders start random."""
    if name.startswith("relay"):
        import dgn_relay
        w = dgn_relay.load_weights()
        for cell, a in ((m.P, "P"), (m.D, "D")):
            cell.weight_ih.zero_(); cell.weight_ih[:, :2] = w[a]["weight_ih"]
            for k in ("weight_hh", "bias_ih", "bias_hh"):
                getattr(cell, k).copy_(w[a][k])
        m.comm.weight.copy_(w["P"]["out_w"]); m.comm.bias.copy_(w["P"]["out_b"])
        m.back.weight.zero_(); m.back.bias.zero_()
        return
    if name == "evmotor":
        from paths import REPO
        g = torch.load(os.path.join(REPO, "cache/decision_motor_rnn/model.pt"), map_location="cpu")
        for cell, pre in ((m.ev, "evidence_rnn"), (m.mo, "motor_rnn")):
            w = g[f"{pre}.weight_ih_l0"]
            cell.weight_ih.zero_(); cell.weight_ih[:, :w.shape[1]] = w
            cell.weight_hh.copy_(g[f"{pre}.weight_hh_l0"])
            cell.bias_ih.copy_(g[f"{pre}.bias_ih_l0"]); cell.bias_hh.copy_(g[f"{pre}.bias_hh_l0"])
        for lin, pre in ((m.comm, "communication"), (m.mo_out, "motor_output")):
            lin.weight.copy_(g[f"{pre}.weight"]); lin.bias.copy_(g[f"{pre}.bias"])
        m.back.weight.zero_(); m.back.bias.zero_()
        return
    gen = synth.load(name)["meta"].get("gen") or dict(variant=name.split("_", 1)[1], comm_gain=2.0, seed=0)
    variant = gen["variant"]
    J, links, Bin, Bz, C = synth.mrnn_params(variant, comm_gain=gen["comm_gain"], seed=int(gen["seed"]))
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    for r in range(m.R):
        m.J[r] = t(J[r].T); m.Bin[r] = t(Bin[r].T); m.Cr[r] = t(C[r].T)
        m.Bz[r] = t(1.5 * Bz[r].T) if variant == "common" else 0.0
    m.b.fill_(math.log(15.0))
    for c in range(m.C):
        lk = links.get((m.src[c], m.tgt[c]))
        if lk is None:
            m.Uc[c] = 0.0
        else:
            m.Uc[c] = t(lk[0].T); m.V[c] = t(lk[1])


def build(name, d, known, ic_bins, post="open"):
    nobs = d["obs"][0].shape[-1]
    u_dim = d["inp"].shape[-1]
    if name == "evmotor":
        return TrueEvMotor(nobs, u_dim, known, ic_bins=ic_bins)
    if name.startswith("relay"):
        return TrueRelay(nobs, u_dim, known, noise=d["meta"]["noise"], post=post)
    return TrueMRNN(len(d["obs"]), nobs, u_dim, known, ic_bins=ic_bins,
                    mean_count=float(np.mean([o.mean() for o in d["obs"]])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--inputs", default="known", choices=["known", "inferred"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ic_bins", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--heldout", type=float, default=0.2)
    ap.add_argument("--init", default="random", choices=["random", "gt"])
    ap.add_argument("--freeze", action="store_true", help="with --init gt: keep the dynamics at the true weights; train only the input encoder/prior and noise")
    ap.add_argument("--freeze_open", action="store_true", help="with --freeze (relay): D's inferred-input weights learn too")
    ap.add_argument("--post", default="open", choices=["open", "closed"], help="relay: open-loop (bidir GRU) or closed-loop (controller reads model state) input posterior")
    ap.add_argument("--iwae", type=int, default=1, help="train on the K-sample importance-weighted bound (relay)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    known = a.inputs == "known"
    tag = ("_cl" if a.post == "closed" else "") + (f"_iw{a.iwae}" if a.iwae > 1 else "")
    out_dir = os.path.join(CEIL, f"truth{'gt' if a.init == 'gt' else ''}{('frzo' if a.freeze_open else 'frz') if a.freeze else ''}{tag}_{a.data}_{a.inputs}_s{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    d = synth.load(a.data)
    sp = d["meta"]["splits"]
    obs_np, _ = pack(d)
    obs = torch.tensor(obs_np, device=dev)
    inp = torch.tensor(d["inp"], device=dev)
    if not known:
        inp = torch.zeros_like(inp)
    m = build(a.data, d, known, a.ic_bins, a.post)
    if a.init == "gt":
        init_gt(m, a.data)
    m = m.to(dev)
    if a.freeze:
        for nm, p in m.named_parameters():
            p.requires_grad_(nm.startswith("inf.") or nm.startswith("enc.") or nm in ("obs_logvar", "b"))
        if a.freeze_open and hasattr(m, "D"):          # relay: D may also take its own inferred input (its process noise)
            m.D.weight_ih.requires_grad_(True)
            gm = torch.ones_like(m.D.weight_ih); gm[:, :2] = 0      # the true message weights stay fixed
            m.D.weight_ih.register_hook(lambda g: g * gm)
    # same held-out neurons as MR-gnODE (train.py / perturb_eval.load_run: rng 1234)
    rng = np.random.default_rng(1234)
    held_in = torch.ones(obs.shape[2], obs.shape[3], device=dev)
    for r, o in enumerate(d["obs"]):
        held_in[r, rng.choice(o.shape[-1], int(round(a.heldout * o.shape[-1])), replace=False)] = 0
    entries = obs.shape[1] * obs.shape[2] * obs.shape[3]

    def loss_fn(idx, sample):
        if sample and a.iwae > 1:          # importance-weighted bound, K samples per trial
            K, B = a.iwae, len(idx)
            ii = idx.repeat(K)
            o = m(obs[ii], inp[ii], held_in, sample=True)
            lw = (-(m.nll(o["y"], obs[ii])).sum((1, 2, 3)) + o["lpq"]).view(K, B)
            return -(torch.logsumexp(lw, 0) - math.log(K)).mean() / entries
        o = m(obs[idx], inp[idx], held_in, sample=sample)
        return m.nll(o["y"], obs[idx]).mean() + o["kl"].mean() / entries

    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], a.lr)
    tr, va = np.array(sp["train"]), torch.tensor(sp["val"], device=dev)
    best, bad, t0 = 1e9, 0, time.time()
    for ep in range(a.epochs):
        m.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), a.bs):
            l = loss_fn(torch.tensor(perm[i:i + a.bs], device=dev), True)
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(loss_fn(va, False))
        if v < best - 1e-5:
            best, bad = v, 0; torch.save(m.state_dict(), os.path.join(out_dir, "model.pt"))
        else:
            bad += 1
        el = time.time() - t0
        if ep % 10 == 0 or bad == 0:
            print(f"ep {ep} val {v:.5f} best {best:.5f} | {el / 60:.1f}m, ETA <= {el / (ep + 1) * (a.epochs - ep - 1) / 60:.0f}m",
                  flush=True)
        if bad >= a.patience:
            break
    m.load_state_dict(torch.load(os.path.join(out_dir, "model.pt"), map_location=dev)); m.eval()
    te = torch.tensor(sp["test"], device=dev)

    def pred(cm):
        with torch.no_grad():
            return torch.cat([m.rate(m(obs[te[i:i + 256]], inp[te[i:i + 256]], held_in, cm)["y"])
                              for i in range(0, len(te), 256)]).cpu().numpy()

    def sig():
        with torch.no_grad():
            return torch.cat([m(obs[te[i:i + 256]], inp[te[i:i + 256]], held_in)["e"]
                              for i in range(0, len(te), 256)]).cpu().numpy()
    res = score(pred, sig, m.src, m.tgt, d, a.data)
    res.update(post=a.post, iwae=a.iwae, init=a.init + (("frzo" if a.freeze_open else "frz") if a.freeze else ""), data=a.data, inputs=a.inputs, seed=a.seed, ic_bins=a.ic_bins, best_val=best, minutes=(time.time() - t0) / 60)
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("fit", "reliance", "silence", "eff_cos", "eff_false", "msg_rec") if k in res}))


if __name__ == "__main__":
    main()
