"""Vectorized MR-gnODE (same architecture as models/mr_gnode.py), with the step-0 fix.

Architecture kept from the workshop model:
  region r : dh_r = g_r * (-h_r + f_r([h_r + sum_c sign_c * W_tgt(m_c), u_r])) / tau
  channel c: dm_c = g_c * (-m_c + f_c([h_src(c), m_c])) / tau_c          (one per directed pair)
  readout  : y_r = L2(L1(h_r))   (two linear layers, as in the original)
  Euler, h += dt * dh

mode="legacy" : u_r = region r's OWN observed activity (the workshop setup: the passthrough).
                h0 = 0 (original used a random xavier draw per batch).
mode="latent" : u_r = external task input to region r only (zeros if none). The observed activity
                is never an input. h0_r = Enc_r(first `ic_bins` bins of region r's held-in neurons),
                m0 = 0. Everything after ic_bins is generated from h0 + task inputs + communication.

Speed: states are kept group-major [G, B, dim] and every per-region / per-channel layer is one
baddbmm over stacked weights, so a time step is ~25 kernels regardless of the number of regions;
the readout runs once on the whole trajectory. train.py additionally CUDA-graphs the train step.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GLinear(nn.Module):
    """G independent Linear layers in one batched matmul: x [G, B, i] -> [G, B, o]."""
    def __init__(self, G, i, o, gain=0.5):
        super().__init__()
        w = torch.empty(G, i, o)
        for g in range(G):
            nn.init.xavier_uniform_(w[g].T, gain=gain)       # same init as original (xavier, gain .5)
        self.w = nn.Parameter(w)
        self.b = nn.Parameter(torch.zeros(G, 1, o))

    def forward(self, x, w=None, b=None):
        return torch.baddbmm(self.b if b is None else b, x, self.w if w is None else w)


class GMLP(nn.Module):
    def __init__(self, G, sizes, out_act=None):
        super().__init__()
        self.layers = nn.ModuleList(GLinear(G, sizes[k], sizes[k + 1]) for k in range(len(sizes) - 1))
        self.out_act = out_act

    def forward(self, x, idx=None):
        n = len(self.layers)
        for k, L in enumerate(self.layers):
            x = L(x) if idx is None else L(x, L.w[idx], L.b[idx])
            if k < n - 1:
                x = torch.tanh(x)
        return self.out_act(x) if self.out_act is not None else x


TAU_MIN = 0.05   # bins. AR(1) time constant tau = TAU_MIN + softplus(raw): a = exp(-1/tau) can reach ~0.
# (with a floor of 1 bin, a >= e^-1 and an UNUSED channel/input pays >= 0.5 log(1 + a^2) nats per dim per bin:
#  a factorised posterior cannot match a correlated prior)


def ar_coef(tau_raw):
    return torch.exp(-1.0 / (TAU_MIN + F.softplus(tau_raw)))


def ar1_kl(mu, lv, pm, plv, tau_raw):
    """KL( prod_t N(mu_t, e^lv_t) || AR(1) prior ), time on dim -2; prior mean pm, stationary log-var plv,
    a = ar_coef(tau_raw). Returns the sum over time and dims (closed form)."""
    a = ar_coef(tau_raw)
    dm, v = mu - pm, lv.exp()
    lvs = plv + torch.log1p(-a * a)
    k0 = 0.5 * (plv - lv[..., :1, :] + (v[..., :1, :] + dm[..., :1, :] ** 2) / plv.exp() - 1)
    kt = 0.5 * (lvs - lv[..., 1:, :] + ((dm[..., 1:, :] - a * dm[..., :-1, :]) ** 2
                                        + v[..., 1:, :] + a * a * v[..., :-1, :]) / lvs.exp() - 1)
    return k0.sum((-1, -2)) + kt.sum((-1, -2))


class MRgnODE(nn.Module):
    def __init__(self, obs_dims, u_dim, mode="latent", d=32, comm_dim=32, hidden=32,
                 tau=0.01, tau_comm=0.01, dt=0.01, ic_bins=3, likelihood="gaussian", use_comm=True,
                 ic_noise=0.0, enc_drop=0.0, vi=False, msg="gated", msg_ib=0.0, tau_k=0.02,
                 u_inf=0, u_enc="causal", u_hidden=64, u_prior="iid", u_tau=5.0, price_dim=0, msg_prior="unit", msg_lag=2, msg_delay=0, u_shared=0, s_enc="open", beta_s=1.0):
        super().__init__()
        assert msg in ("gated", "lin", "rate", "phi", "phik")
        self.msg, self.msg_ib = msg, msg_ib
        # msg_lag (non-gated messages): 2 = legacy (target at t sees source state t-2: message formed from the
        # pre-update state, applied next step); 1 = target at t sees source state t-1; 0 = same step (two-pass:
        # provisional update, messages from the provisional source states, final update with those messages)
        # 3 = learned per-channel mixture of delays 0/1/2 (softmax weights, lag_w)
        assert msg_lag in (0, 1, 2, 3) and (msg_lag == 2 or msg != "gated")
        # msg_delay D > 0: pure delay, the target at t sees phi(source state after step t-D) (D = 1 is msg_lag 1)
        assert msg_delay == 0 or msg != "gated"
        self.msg_delay = msg_delay
        self.msg_lag = 1 if msg_delay else msg_lag
        self.u_inf, self.u_enc, self.u_task, self.u_prior = u_inf, u_enc, u_dim, u_prior
        self.ic_noise, self.enc_drop, self.vi = ic_noise, enc_drop, vi
        R = len(obs_dims)
        self.R, self.d, self.k, self.mode, self.ic_bins = R, d, comm_dim, mode, ic_bins
        self.obs_dims, self.nmax = list(obs_dims), max(obs_dims)
        self.tau, self.tau_comm, self.dt, self.lik, self.use_comm = tau, tau_comm, dt, likelihood, use_comm
        self.U = self.nmax if mode == "legacy" else u_dim + u_inf + price_dim + u_shared
        # u_shared: one inferred input shared by ALL regions (each region reads it with its own weights), priced ONCE.
        # Without it, a drive common to R regions costs R x the nats as private inputs but once as a message, so the
        # information price itself favours routing common drive through messages.
        self.u_shared = u_shared
        # s_enc "closed": the shared input comes from the same closed-loop controller as the private inputs
        # (the open-loop shared posterior is inefficient and over-pays nats); needs u_enc "closed"
        self.s_closed = bool(u_shared) and s_enc == "closed"
        self.register_buffer("beta_s", torch.tensor(float(beta_s)))   # relative price of the shared input (1 = same as private inputs; train.py may adapt it)
        assert not self.s_closed or u_enc == "closed"
        assert u_shared == 0 or u_inf > 0
        # price conditioning (YOTO-style): the information prices (log beta_u, log beta_m), scaled to [-1,1], are given
        # to the dynamics (constant input channels), the input encoder and a per-channel message gain
        self.P = price_dim
        self.msg_prior = msg_prior     # message info cost: "unit" = KL to N(0,1) per bin; "ar1" = learned AR(1) code;
        # "ar1n" = AR(1) channel noise with unit innovations and an AR(1) prior of the same covariance: the KL is only
        # the unpredictable part of the code, 0.5*sum (d_t - a d_{t-1})^2, so a constant (dead) channel costs 0 nats
        self.price_default = None      # [P] used when forward gets no price (evaluation at a chosen price)
        self.u_rec = None              # eval: record each step's full input [R,B,U] (list)
        self.u_fix = None              # eval: replay recorded inputs instead of encoding (inputs cannot compensate)
        self.cut_from = None           # eval: apply cmask only from this bin on (time-resolved silencing)
        self.u_cut = None              # forecasting: inferred inputs after bin u_cut replaced by the prior prediction
        pairs = [(s, t) for s in range(R) for t in range(R) if s != t]     # same channel order as original
        self.C = len(pairs)
        if msg_lag == 3:
            self.lag_logit = nn.Parameter(torch.zeros(self.C, 3))
        self.register_buffer("src", torch.tensor([p[0] for p in pairs]))
        self.register_buffer("tgt", torch.tensor([p[1] for p in pairs]))
        Tm = torch.zeros(R, self.C)
        Tm[self.tgt, torch.arange(self.C)] = 1.0
        self.register_buffer("Tmat", Tm)                                    # target <- channel incidence
        om = torch.zeros(R, self.nmax)
        for r, n in enumerate(obs_dims):
            om[r, :n] = 1
        self.register_buffer("obs_mask", om)

        H = hidden
        self.flow = GMLP(R, [d + self.U, H, H, d])
        self.gate = GMLP(R, [d + self.U, H, d], out_act=torch.sigmoid)
        self.cflow = GMLP(self.C, [d + comm_dim, H // 2, H // 2, comm_dim])
        self.cgate = GMLP(self.C, [d + comm_dim, H // 2, comm_dim], out_act=torch.sigmoid)
        self.c2r = GMLP(R, [comm_dim, d, d])                                # one per TARGET region
        self.comm_signs = nn.Parameter(torch.ones(self.C))
        if msg != "gated":
            # step 2: source-derived messages m_c = K_c * phi_c(source), effect on target = U_c m_c (linear)
            if msg == "lin":
                self.phi = GMLP(self.C, [d, comm_dim])
            elif msg == "rate":
                self.phi = GMLP(self.C, [self.nmax, comm_dim])
                self.register_buffer("rate_scale", torch.ones(R, self.nmax))     # 1/mean rate, set by train.py
            else:
                self.phi = GMLP(self.C, [d, H, comm_dim])
            self.U_out = GLinear(self.C, comm_dim, d)
            if msg == "phik":   # stable diagonal LTI filter, a = exp(-dt/tau), tau = 2ms + softplus(.)
                self.k_raw = nn.Parameter(torch.full((self.C, 1, comm_dim), math.log(math.expm1(tau_k - 0.002))))
        self.read = nn.ModuleList([GLinear(R, d, H // 2), GLinear(R, H // 2, self.nmax)])
        if msg_prior in ("ar1", "ar1n") and msg != "gated":   # same coding scheme as the inferred inputs (fair nats)
            self.m_prior_mu = nn.Parameter(torch.zeros(self.C, 1, 1, comm_dim))
            self.m_tau_raw = nn.Parameter(torch.full((self.C, 1, 1, comm_dim), math.log(math.expm1(u_tau - TAU_MIN))))
        if msg_prior == "ar1" and msg != "gated":
            self.m_prior_lv = nn.Parameter(torch.zeros(self.C, 1, 1, comm_dim))
            # learned channel noise (log-variance) per channel/dim, like the inputs' posterior variance:
            # a nearly noiseless channel is one parameter away; its cost is still charged by the KL
            self.m_lv = nn.Parameter(torch.full((self.C, 1, comm_dim), -2.0))
        if price_dim and msg != "gated":
            self.price_gain = nn.Sequential(nn.Linear(price_dim, 32), nn.Tanh(), nn.Linear(32, 2 * self.C * comm_dim))
            nn.init.zeros_(self.price_gain[2].weight); nn.init.zeros_(self.price_gain[2].bias)
        if mode == "latent":
            # VI: encoder -> (mu, logvar) of q(h0_r | first ic_bins of region r); learned Gaussian prior per region
            self.enc = GMLP(R, [ic_bins * self.nmax, 64, 2 * d if vi else d])
            if vi:
                self.prior_mu = nn.Parameter(torch.zeros(R, 1, d))
                self.prior_logvar = nn.Parameter(torch.zeros(R, 1, d))
        if u_inf:
            # step 3: inferred inputs u_t^r ~ q(u_t | region r's own held-in data, x_{1:t} (causal) or x_{1:T} (bidir)),
            # learned Gaussian prior per region/dim, KL charged per time step (train.py --beta_u)
            # u_enc "global": each region's input posterior reads ALL regions' held-in data (bidirectional)
            bi = u_enc in ("bidir", "global")
            nin = (R * self.nmax if u_enc == "global" else self.nmax) + price_dim
            if u_enc == "closed":
                # closed-loop (state-feedback) posterior: q(u_t | all regions' data features_t, model state h_{t-1}).
                # A controller reads the generator's state each step, so it can correct error the dynamics have
                # accumulated (inference error otherwise compounds through messages into integrating targets).
                assert u_prior == "ar1"
                self.u_rnn = nn.ModuleList([nn.GRU(R * self.nmax + price_dim, u_hidden, batch_first=True, bidirectional=True)])
                self.u_ctrl = nn.GRUCell(2 * u_hidden + R * d, u_hidden)
                self.u_out = nn.Linear(u_hidden, R * 2 * u_inf)
            else:
                self.u_rnn = nn.ModuleList(nn.GRU(nin, u_hidden, batch_first=True, bidirectional=bi) for _ in range(R))
                self.u_out = GLinear(R, u_hidden * (2 if bi else 1), 2 * u_inf)
            if u_shared:
                self.s_rnn = nn.GRU(R * self.nmax + price_dim, u_hidden, batch_first=True, bidirectional=True)
                self.s_out = nn.Linear(2 * u_hidden, 2 * u_shared)
                self.s_prior_mu = nn.Parameter(torch.zeros(u_shared)); self.s_prior_lv = nn.Parameter(torch.zeros(u_shared))
                self.s_tau_raw = nn.Parameter(torch.full((u_shared,), math.log(math.expm1(u_tau - TAU_MIN))))
                if s_enc == "closed":
                    self.s_out_c = nn.Linear(u_hidden, 2 * u_shared)
            self.u_prior_mu = nn.Parameter(torch.zeros(R, 1, 1, u_inf))
            self.u_prior_lv = nn.Parameter(torch.zeros(R, 1, 1, u_inf))
            if u_prior == "ar1":   # LFADS-style AR(1) prior: u_t = a u_{t-1} + N(0, s^2(1-a^2)), tau = 1 + softplus (bins)
                self.u_tau_raw = nn.Parameter(torch.full((R, 1, 1, u_inf), math.log(math.expm1(u_tau - TAU_MIN))))
        if vi and likelihood == "gaussian":
            self.obs_logvar = nn.Parameter(torch.full((R, self.nmax), -4.0))   # per-neuron noise variance

    def forward(self, obs, inp, held_in=None, cmask=None, return_states=False, sample=None, cd_mask=None, price=None):
        """obs [B,T,R,nmax] (zero-padded), inp [B,T,R,U_task]; held_in [R,nmax] 0/1 visible neurons;
        cmask [C] multiplies each channel's effect on its target (ablation)."""
        B, T = obs.shape[:2]
        if self.P and price is None:
            price = (self.price_default if self.price_default is not None else obs.new_zeros(self.P))[None].expand(B, -1)
        vis = obs * (held_in if held_in is not None else self.obs_mask)[None, None]
        if cd_mask is not None:   # coordinated dropout: encoders see a random subset (rescaled); loss on the rest
            vis = vis * cd_mask
        if cmask is None:
            cmask = obs.new_ones(self.C)
        if not self.use_comm:
            cmask = cmask * 0
        if self.mode == "legacy":
            U = vis.permute(1, 2, 0, 3)                                     # [T,R,B,n]
            h = obs.new_zeros(self.R, B, self.d)
        else:
            U = inp.permute(1, 2, 0, 3)
            if self.P:
                U = torch.cat([U, price[None, None].expand(T, self.R, B, self.P)], -1)
            closed = self.u_inf and self.u_enc == "closed"
            if closed:
                vall = vis.reshape(B, T, -1)
                if self.P:
                    vall = torch.cat([vall, price[:, None].expand(B, T, self.P)], -1)
                Fc = self.u_rnn[0](vall)[0]                                 # [B,T,2H]
                kl_u, cst, u_prev, UM = obs.new_zeros(self.R, B), obs.new_zeros(B, self.u_ctrl.hidden_size), None, []
                s_prev = None
                smp = self.training if sample is None else sample
            ks_tot = obs.new_zeros(B)                                       # raw shared-input nats [B]
            if self.u_inf and not closed:
                venc = torch.cat([vis, price[:, None, None].expand(B, T, self.R, self.P)], -1) if self.P else vis
                if self.u_enc == "global":
                    vall = vis.reshape(B, T, -1)
                    if self.P:
                        vall = torch.cat([vall, price[:, None].expand(B, T, self.P)], -1)
                    enc = torch.stack([self.u_rnn[r](vall)[0] for r in range(self.R)])
                else:
                    enc = torch.stack([self.u_rnn[r](venc[:, :, r])[0] for r in range(self.R)])   # [R,B,T,H]
                z = self.u_out(enc.reshape(self.R, B * T, -1)).reshape(self.R, B, T, -1)
                umu, ulv = z[..., :self.u_inf], z[..., self.u_inf:].clamp(-8, 4)
                pm, plv = self.u_prior_mu, self.u_prior_lv
                if self.u_prior == "ar1":   # closed-form KL(prod_t q(u_t) || AR(1) Markov prior)
                    a = ar_coef(self.u_tau_raw)
                    dm, v = umu - pm, ulv.exp()
                    lvs = plv + torch.log1p(-a * a)                        # log innovation variance
                    k0 = 0.5 * (plv - ulv[:, :, :1] + (v[:, :, :1] + dm[:, :, :1] ** 2) / plv.exp() - 1)
                    kt = 0.5 * (lvs - ulv[:, :, 1:] + ((dm[:, :, 1:] - a * dm[:, :, :-1]) ** 2
                                                         + v[:, :, 1:] + a * a * v[:, :, :-1]) / lvs.exp() - 1)
                    kl_u = k0.sum((-1, -2)) + kt.sum((-1, -2))
                else:
                    kl_u = 0.5 * (plv - ulv + (ulv.exp() + (umu - pm) ** 2) / plv.exp() - 1).sum((-1, -2))   # [R,B]
                us = umu + (0.5 * ulv).exp() * torch.randn_like(umu) if (self.training if sample is None else sample) else umu
                if self.u_cut is not None:   # forecast: after u_cut only the prior's prediction (no data after u_cut)
                    tt = torch.arange(T, device=us.device)
                    steps = (tt - self.u_cut).clamp_min(0).float()[None, None, :, None]
                    ar = ar_coef(self.u_tau_raw) if self.u_prior == "ar1" else torch.zeros_like(pm)
                    pred = pm + ar ** steps * (us[:, :, self.u_cut:self.u_cut + 1] - pm)
                    us = torch.where((tt > self.u_cut)[None, None, :, None], pred, us)
                U = torch.cat([U, us.permute(2, 0, 1, 3)], -1)                # [T,R,B,U_task+u_inf]
            if self.u_inf and self.u_shared and not self.s_closed:
                if True:
                    vs = vis.reshape(B, T, -1)
                    if self.P:
                        vs = torch.cat([vs, price[:, None].expand(B, T, self.P)], -1)
                    zs = self.s_out(self.s_rnn(vs)[0])
                    smu, slv = zs[..., :self.u_shared], zs[..., self.u_shared:].clamp(-8, 4)
                    kl_s = ar1_kl(smu, slv, self.s_prior_mu, self.s_prior_lv, self.s_tau_raw)    # [B]
                    kl_u = kl_u + self.beta_s * kl_s[None] / self.R         # charged once in total
                    ks_tot = kl_s
                    ss = smu + (0.5 * slv).exp() * torch.randn_like(smu) if (self.training if sample is None else sample) else smu
                    U = torch.cat([U, ss.permute(1, 0, 2)[:, None].expand(T, self.R, B, self.u_shared)], -1)
            e0 = vis[:, :self.ic_bins].permute(2, 0, 1, 3).reshape(self.R, B, -1)
            if self.training and self.enc_drop > 0:
                e0 = torch.nn.functional.dropout(e0, self.enc_drop)
            h = self.enc(e0)
            kl = None
            if self.vi:
                mu, lv = h[..., :self.d], h[..., self.d:].clamp(-8, 4)
                pm, plv = self.prior_mu, self.prior_logvar
                kl = 0.5 * (plv - lv + (lv.exp() + (mu - pm) ** 2) / plv.exp() - 1).sum(-1)   # [R,B] nats
                if self.training if sample is None else sample:
                    h = mu + (0.5 * lv).exp() * torch.randn_like(mu)
                else:
                    h = mu
            if self.training and self.ic_noise > 0:          # stand-in for a posterior over h0 (step 1 = proper VI)
                h = h + self.ic_noise * torch.randn_like(h)
        m = obs.new_zeros(self.C, B, self.k)
        # gather per-target weights for each channel once per forward
        c2r_w = [(L.w[self.tgt], L.b[self.tgt]) for L in self.c2r.layers]
        sgn = (self.comm_signs * cmask)[:, None, None] if cmask.dim() == 1 else \
            (self.comm_signs[None] * cmask).T[:, :, None]                 # per-trial mask [B,C] -> [C,B,1]
        Tmat, src = self.Tmat, self.src
        noisy = self.msg != "gated" and self.msg_ib > 0 and (self.training if sample is None else sample)
        if self.msg == "phik":
            a = torch.exp(-self.dt / (0.002 + F.softplus(self.k_raw)))     # [C,1,k] in (0,1)
        Hs, Ms, Es, msg_cost, PH = [], [], [], 0.0, []
        pg, mlv = None, None
        if self.P and self.msg != "gated":       # price -> per-channel message gain (and noise offset for ar1 code)
            g2 = self.price_gain(price).view(B, 2, self.C, self.k).permute(1, 2, 0, 3)   # [2,C,B,k]
            pg = g2[0].exp()
        if self.msg_prior == "ar1" and self.msg != "gated":
            mlv = (self.m_lv + (g2[1] if self.P else 0.0)).clamp(-8, 4)                 # [C,B or 1,k]
        am, eps = None, None
        if self.msg_prior == "ar1n" and self.msg != "gated":
            am = ar_coef(self.m_tau_raw)[:, :, 0]                                       # [C,1,k]
        if self.msg_lag == 3:
            wl = torch.softmax(self.lag_logit, -1)[:, None, None, :]           # [C,1,1,3]
            P1 = P2 = obs.new_zeros(self.C, B, self.k)
        if self.msg_delay:
            dbuf = [obs.new_zeros(self.C, B, self.k)] * self.msg_delay
        sgn_all = sgn
        for t in range(T):
            sgn = sgn_all if (self.cut_from is None or t >= self.cut_from) else self.comm_signs[:, None, None]
            if self.msg_delay:
                e = self.U_out(dbuf[0]) * sgn
            elif self.msg_lag == 3:                                               # lagged part of this step's message
                m_lag = wl[..., 1] * P1 + wl[..., 2] * P2
                e = self.U_out(m_lag) * sgn
            elif self.msg == "gated":
                e = torch.tanh(torch.baddbmm(c2r_w[0][1], m, c2r_w[0][0]))
                e = torch.baddbmm(c2r_w[1][1], e, c2r_w[1][0]) * sgn        # [C,B,d]
            else:
                e = self.U_out(m) * sgn                                     # message sent last step
            cin = torch.matmul(Tmat, e.reshape(self.C, -1)).reshape(self.R, B, self.d)
            Ut = U[t]
            if self.mode != "legacy" and closed:                            # closed-loop input for this step
                cst = self.u_ctrl(torch.cat([Fc[:, t], h.permute(1, 0, 2).reshape(B, -1)], -1), cst)
                zc = self.u_out(cst).view(B, self.R, 2 * self.u_inf).permute(1, 0, 2)    # [R,B,2u]
                cmu, clv = zc[..., :self.u_inf], zc[..., self.u_inf:].clamp(-8, 4)
                ut = cmu + (0.5 * clv).exp() * torch.randn_like(cmu) if smp else cmu
                ppm, pplv = self.u_prior_mu[:, 0], self.u_prior_lv[:, 0]                  # [R,1,u]
                if u_prev is not None:
                    aa = ar_coef(self.u_tau_raw)[:, 0]
                    ppm, pplv = ppm + aa * (u_prev - ppm), pplv + torch.log1p(-aa * aa)
                kl_u = kl_u + 0.5 * (pplv - clv + (clv.exp() + (cmu - ppm) ** 2) / pplv.exp() - 1).sum(-1)
                u_prev = ut; UM.append(cmu)
                Ut = torch.cat([Ut, ut], -1)
                if self.s_closed:                                           # shared input, same controller, priced once
                    zsc = self.s_out_c(cst)
                    smu, slv = zsc[..., :self.u_shared], zsc[..., self.u_shared:].clamp(-8, 4)      # [B,s]
                    st = smu + (0.5 * slv).exp() * torch.randn_like(smu) if smp else smu
                    spm, splv = self.s_prior_mu, self.s_prior_lv
                    if s_prev is not None:
                        sa = ar_coef(self.s_tau_raw)
                        spm, splv = spm + sa * (s_prev - spm), splv + torch.log1p(-sa * sa)
                    ks_t = (0.5 * (splv - slv + (slv.exp() + (smu - spm) ** 2) / splv.exp() - 1).sum(-1))
                    kl_u = kl_u + self.beta_s * ks_t[None] / self.R
                    ks_tot = ks_tot + ks_t
                    s_prev = st
                    Ut = torch.cat([Ut, st[None].expand(self.R, B, self.u_shared)], -1)
            if self.u_rec is not None:
                self.u_rec.append(Ut)
            if self.u_fix is not None:
                Ut = self.u_fix[t]
            hx = torch.cat([h + cin, Ut], -1)
            hs = h if self.msg_lag == 2 else None
            h_prev = h
            h = h + (self.dt / self.tau) * self.gate(hx) * (self.flow(hx) - h)
            if hs is None:
                hs = h                                                      # lag 1/0: message from the updated source
            if self.msg == "gated":
                mx = torch.cat([h_prev[src], m], -1)
            elif self.msg == "rate":
                y = self.read[1](self.read[0](hs))                          # [R,B,nmax] source rates
                mx = (self.rate(y) * self.rate_scale[:, None] * self.obs_mask[:, None])[src]
            else:
                mx = hs[src]
            if self.msg == "gated":
                m = m + (self.dt / self.tau_comm) * self.cgate(mx) * (self.cflow(mx) - m)
            else:
                ph = self.phi(mx)                                           # [C,B,k]
                if pg is not None:
                    ph = ph * pg
                if self.msg_ib > 0:      # Gaussian channel, unit noise: info cost 0.5|phi|^2 nats (KL to N(0,1))
                    if self.msg_prior in ("ar1", "ar1n"):
                        PH.append(ph)
                    else:
                        msg_cost = msg_cost + 0.5 * (ph ** 2).sum(-1)       # [C,B]
                    if noisy:
                        if am is not None:   # AR(1) noise, unit innovations, stationary start
                            eps = torch.randn_like(ph) / (1 - am * am).sqrt() if eps is None else am * eps + torch.randn_like(ph)
                            ph = ph + eps
                        else:
                            ph = ph + (torch.randn_like(ph) if mlv is None else (0.5 * mlv).exp() * torch.randn_like(ph))
                m = a * m + (1 - a) * ph if self.msg == "phik" else ph
                if self.msg_delay:
                    dbuf = dbuf[1:] + [m]
                if self.msg_lag == 3:
                    P2, P1 = P1, m
                    m = wl[..., 0] * m + m_lag
                if self.msg_lag in (0, 3):   # same step: redo this step's update with the message just formed
                    e = self.U_out(m) * sgn
                    cin = torch.matmul(Tmat, e.reshape(self.C, -1)).reshape(self.R, B, self.d)
                    hx = torch.cat([h_prev + cin, Ut], -1)
                    h = h_prev + (self.dt / self.tau) * self.gate(hx) * (self.flow(hx) - h_prev)
            Hs.append(h); Ms.append(m); Es.append(e)                        # readout after the update
        if PH:
            P_ = torch.stack(PH, 2)                                         # [C,B,T,k] channel means, unit noise
            if am is not None:   # KL between Gaussian processes of equal covariance = Mahalanobis of the mean gap
                a4, dlt = am[:, :, None], P_ - self.m_prior_mu
                msg_cost = 0.5 * ((1 - a4 * a4) * dlt[:, :, :1] ** 2).sum((-1, -2)) + \
                    0.5 * ((dlt[:, :, 1:] - a4 * dlt[:, :, :-1]) ** 2).sum((-1, -2))
            else:
                msg_cost = ar1_kl(P_, mlv[:, :, None].expand_as(P_), self.m_prior_mu, self.m_prior_lv, self.m_tau_raw)   # [C,B]
        Hst = torch.stack(Hs, 2)                                            # [R,B,T,d]
        z = self.read[1](self.read[0](Hst.reshape(self.R, B * T, self.d)))
        y = z.reshape(self.R, B, T, self.nmax).permute(1, 2, 0, 3)          # [B,T,R,n]
        out = dict(y=y)
        if self.mode == "latent" and self.vi:
            out["kl"] = kl.transpose(0, 1)                                  # [B,R]
        if self.mode == "latent" and self.u_inf:
            out["kl_u"] = kl_u.transpose(0, 1)                              # [B,R] nats summed over time
            if self.u_shared:
                out["kl_s"] = ks_tot                                        # [B] raw shared-input nats (unpriced)
            if return_states:
                out["u"] = torch.stack(UM, 2).permute(1, 2, 0, 3) if closed else umu.permute(1, 2, 0, 3)   # [B,T,R,u_inf] means
        if self.msg != "gated" and self.msg_ib > 0:
            out["msg_nats"] = msg_cost.transpose(0, 1)                      # [B,C] summed over time
        if return_states:
            out.update(h=Hst.permute(1, 2, 0, 3), m=torch.stack(Ms, 2).permute(1, 2, 0, 3),
                       e=torch.stack(Es, 2).permute(1, 2, 0, 3))            # e: channel effect on target [B,T,C,d]
        return out

    def rate(self, y):
        return torch.exp(y.clamp(-10, 8)) if self.lik == "poisson" else y

    def loss(self, y, obs, mask=None):
        msk = self.obs_mask if mask is None else mask
        if msk.dim() == 2:
            msk = msk[None, None]
            return (self._nll(y, obs) * msk).sum() / (msk.sum() * y.shape[0] * y.shape[1])
        return (self._nll(y, obs) * msk).sum() / msk.sum().clamp_min(1.0)

    def _nll(self, y, obs):
        if self.lik == "poisson":
            l = torch.exp(y.clamp(-10, 8)) - obs * y
        elif self.vi:
            lv = self.obs_logvar[None, None]
            l = 0.5 * (lv + (y - obs) ** 2 / lv.exp())
        else:
            l = (y - obs) ** 2
        return l
