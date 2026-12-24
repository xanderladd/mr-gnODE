"""Train + evaluate one MR-gnODE run on a synthetic dataset.

  python train.py --data evmotor --mode latent --seed 0
  python train.py --data evmotor --mode legacy --no-comm

Outputs (paths.RUNS/<name>/): config.json, log.jsonl (every epoch), metrics.json, model.pt.
Metrics on held-out TEST trials:
  r2_clean     variance-weighted R^2 of predicted mean (rate or state) vs the noise-free ground truth,
               per region, split by held-in / held-out (co-smoothing) neurons, and forecast-only bins
  bps          Poisson bits/spike on held-out neurons (poisson datasets)
  ablate       r2_clean per region with each communication channel zeroed at test time, and all zeroed
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import synth
from model import MRgnODE

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="evmotor")
    ap.add_argument("--mode", default="latent", choices=["latent", "legacy"])
    ap.add_argument("--no-comm", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--comm_dim", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--ic_bins", type=int, default=3)
    ap.add_argument("--heldout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ic_noise", type=float, default=None, help="default 0.3 (deterministic) / 0 (VI)")
    ap.add_argument("--enc_drop", type=float, default=None, help="default 0.3 (deterministic) / 0 (VI)")
    ap.add_argument("--vi", type=int, default=0, help="variational posterior over initial states + KL")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--kl_warm", type=int, default=30, help="epochs of linear KL warm-up; no checkpoint selection before")
    ap.add_argument("--n_samp", type=int, default=10, help="posterior samples averaged for test predictions")
    ap.add_argument("--msg", default="gated", choices=["gated", "lin", "rate", "phi", "phik"],
                    help="message form (step 2): gated = workshop channel ODE; others = source-derived readout")
    ap.add_argument("--msg_ib", type=float, default=0.0, help="weight of the message information cost (unit-noise channel)")
    ap.add_argument("--tau_k", type=float, default=0.02, help="initial time constant of the phik message filter (s)")
    ap.add_argument("--u_inf", type=int, default=0, help="inferred input dims per region (step 3; 0 = off)")
    ap.add_argument("--u_enc", default="causal", choices=["causal", "bidir", "global", "closed"])
    ap.add_argument("--beta_s", type=float, default=1.0, help="relative price of the shared input (Occam tie-breaker > 1)")
    ap.add_argument("--s_geco", type=float, default=0.0, help="lexicographic Occam: raise beta_s while the true ELBO stays "
                    "within this many nats/trial of its best (0 = off; beta_s fixed)")
    ap.add_argument("--geco_lr", type=float, default=0.1, help="log-rate of the beta_s controller per epoch")
    ap.add_argument("--s_enc", default="open", choices=["open", "closed"], help="shared-input posterior: open-loop GRU or the closed-loop controller")
    ap.add_argument("--u_shared", type=int, default=0, help="dims of one inferred input shared by all regions (priced once)")
    ap.add_argument("--msg_delay", type=int, default=0, help="pure message delay in bins (>0 overrides msg_lag; target at t "
                    "sees source state t-D). Set from a dataset's documented delay with --msg_delay -1")
    ap.add_argument("--msg_lag", type=int, default=2, choices=[0, 1, 2, 3], help="message delay in steps (2 = legacy; 3 = learned mixture of 0/1/2)")
    ap.add_argument("--cd_unit", default="entry", choices=["entry", "neuron"], help="coordinated dropout per entry, or whole neurons per trial")
    ap.add_argument("--u_prior", default="iid", choices=["iid", "ar1"], help="inferred-input prior")
    ap.add_argument("--u_tau", type=float, default=5.0, help="initial AR(1) prior time constant (bins)")
    ap.add_argument("--cd", type=float, default=0.0, help="coordinated dropout rate: fraction of held-in entries hidden "
                    "from the encoders each step; training loss only on hidden entries + held-out neurons")
    ap.add_argument("--yoto", type=int, default=0, help="price-conditioned training: per-trial log10 beta_u, log10 "
                    "beta_m drawn uniformly from --lbu/--lbm and given to the model; one fit covers the price box")
    ap.add_argument("--msg_prior", default="unit", choices=["unit", "ar1", "ar1n"], help="message info code (ar1 = same as inputs; ar1n = AR(1) noise, zero floor)")
    ap.add_argument("--lbu", default="-1,1.5", help="log10 beta_u range (yoto)")
    ap.add_argument("--lbm", default="-2,1.5", help="log10 beta_m range (yoto; message info price)")
    ap.add_argument("--beta_u", type=float, default=1.0, help="KL weight of inferred inputs")
    ap.add_argument("--no_task_inp", action="store_true", help="withhold the known external inputs (zeros)")
    ap.add_argument("--pert_train", default="", help="'s:frac': replace frac of TRAIN trials by GT trials with region s "
                    "silenced (synth silence file) and zero the model's channels leaving s on those trials")
    ap.add_argument("--select", default="heldout", choices=["all", "heldout"],
                    help="model selection on val loss of all neurons or of held-out neurons only (co-smoothing)")
    ap.add_argument("--init_bias", type=int, default=1, help="init readout bias at log mean count (poisson) / mean")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--n_train", type=int, default=0, help="subsample training trials (0 = all)")
    ap.add_argument("--no_graph", action="store_true", help="disable CUDA-graph capture of the train step")
    ap.add_argument("--name", default="")
    ap.add_argument("--tag", default="step0")
    a = ap.parse_args(argv)
    for k in ("ic_noise", "enc_drop"):
        if getattr(a, k) is None:
            setattr(a, k, 0.0 if a.vi else 0.3)
    return a


def pack(d):
    R = len(d["obs"])
    N, T = d["obs"][0].shape[:2]
    nmax = max(o.shape[-1] for o in d["obs"])
    obs, clean = np.zeros((N, T, R, nmax), np.float32), np.zeros((N, T, R, nmax), np.float32)
    for r in range(R):
        obs[:, :, r, :d["obs"][r].shape[-1]] = d["obs"][r]
        clean[:, :, r, :d["clean"][r].shape[-1]] = d["clean"][r]
    return obs, clean


def r2(pred, true, mask):
    """variance-weighted R^2 over [N, T, n] entries where mask [n] is 1; per-neuron mean as baseline."""
    p, t = pred[..., mask > 0], true[..., mask > 0]
    sst = ((t - t.mean((0, 1), keepdims=True)) ** 2).sum()
    return float(1 - ((p - t) ** 2).sum() / sst)


@torch.no_grad()
def predict(model, obs, inp, held_in, cmask=None, bs=512):
    """posterior-predictive mean rate: average over model.n_samp posterior samples (VI) or one pass."""
    K = getattr(model, "n_samp", 1) if model.vi else 1
    out = 0
    for _ in range(K):
        ys = [model(obs[i:i + bs], inp[i:i + bs], held_in, cmask, sample=K > 1)["y"] for i in range(0, len(obs), bs)]
        out = out + model.rate(torch.cat(ys))
    return (out / K).cpu().numpy()


def ridge_cv_r2(X, Y, lam=1e-2, folds=2):
    """X [N,T,p], Y [N,T,k]; trial-wise K-fold ridge (standardized X), variance-weighted R^2 of Y."""
    N = len(X); idx = np.arange(N); err, sst = 0.0, 0.0
    for f in range(folds):
        te = idx % folds == f; tr = ~te
        Xtr, Ytr = X[tr].reshape(-1, X.shape[-1]), Y[tr].reshape(-1, Y.shape[-1])
        mx, sx, my = Xtr.mean(0), Xtr.std(0) + 1e-6, Ytr.mean(0)
        A = (Xtr - mx) / sx
        W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Ytr - my))
        Xte, Yte = X[te].reshape(-1, X.shape[-1]), Y[te].reshape(-1, Y.shape[-1])
        err += (((Xte - mx) / sx @ W + my - Yte) ** 2).sum(); sst += ((Yte - Yte.mean(0)) ** 2).sum()
    return float(1 - err / sst)


@torch.no_grad()
def message_metrics(model, obs, inp, held_in, gt_comm, kl_norm):
    """message recovery (GT message decoded from each learned channel's effect on its target),
    per-channel effect share, message info (nats/bin) and test ELBO terms."""
    out = {}
    o = model(obs, inp, held_in, return_states=True)
    E = o["e"].cpu().numpy()                                         # [B,T,C,d]
    keys = [f"{model.src[c].item()}->{model.tgt[c].item()}" for c in range(model.C)]
    rec = {}
    for gk, Y in gt_comm.items():
        tgt = int(gk.split("->")[1])
        Y = Y[:, :E.shape[1]]
        rec[gk] = {k: ridge_cv_r2(E[:, :, c], Y) for c, k in enumerate(keys) if model.tgt[c].item() == tgt}
        cs = [c for c in range(model.C) if model.tgt[c].item() == tgt]
        rec[gk]["all_into_tgt"] = ridge_cv_r2(E[:, :, cs].reshape(*E.shape[:2], -1), Y)
    out["msg_recovery"] = rec
    var = E.var((0, 1)).sum(-1)                                      # effect variance per channel
    out["effect_var"] = {k: float(var[c]) for c, k in enumerate(keys)}
    if "msg_nats" in o:
        out["msg_nats_per_bin"] = {k: float(o["msg_nats"][:, c].mean() / obs.shape[1]) for c, k in enumerate(keys)}
    nll = model.loss(o["y"], obs).item()
    out["test_nll"] = nll                                            # per observed entry, all neurons
    out["test_kl"] = float(o["kl"].sum(1).mean() / kl_norm) if "kl" in o else 0.0
    out["test_msg"] = float(o["msg_nats"].sum(1).mean() / kl_norm) if "msg_nats" in o else 0.0
    return out


@torch.no_grad()
def lagged(X, lags=range(-2, 5)):
    """stack time-shifted copies of X [N,T,p] (u at t+l predicts the true input at t), zero-padded."""
    out = []
    for l in lags:
        Z = np.zeros_like(X)
        if l >= 0: Z[:, :X.shape[1] - l] = X[:, l:]
        else: Z[:, -l:] = X[:, :l]
        out.append(Z)
    return np.concatenate(out, -1)


@torch.no_grad()
def input_metrics(model, obs, inp, held_in, d, te, kl_norm):
    """recovery (CV ridge R^2) of each region's TRUE external input, and of the hidden common drive if stored,
    from that region's inferred-input posterior mean; inferred-input info (nats/bin) per region."""
    o = model(obs, inp, held_in, return_states=True)
    U = o["u"].cpu().numpy()                                          # [B,T,R,du]
    true_inp = d["inp"][te]                                           # [B,T,R,Utask]
    out = {"u_nats_per_bin": {r: float(o["kl_u"][:, r].mean() / obs.shape[1]) for r in range(model.R)},
           "test_klu": float(o["kl_u"].sum(1).mean() / kl_norm), "u_recovery": {}}
    for r in range(model.R):
        rec = {}
        if np.abs(true_inp[:, :, r]).sum() > 0:
            rec["own_input"] = ridge_cv_r2(U[:, :, r], true_inp[:, :, r])
            rec["own_input_lag"] = ridge_cv_r2(lagged(U[:, :, r]), true_inp[:, :, r])
        if "drive" in d:
            rec["common_drive"] = ridge_cv_r2(U[:, :, r], d["drive"][te])
            rec["common_drive_lag"] = ridge_cv_r2(lagged(U[:, :, r]), d["drive"][te])
        for s_ in range(model.R):                                    # does region r's input carry OTHER regions' inputs?
            if s_ != r and np.abs(true_inp[:, :, s_]).sum() > 0:
                rec[f"input_of_{s_}"] = ridge_cv_r2(U[:, :, r], true_inp[:, :, s_])
        out["u_recovery"][r] = rec
    return out


def evaluate(model, obs, clean, inp, held_in, lik, ic_bins):
    R = obs.shape[2]
    hin = held_in.cpu().numpy()
    hout = model.obs_mask.cpu().numpy() * (1 - hin)
    ob, cl = obs.cpu().numpy(), clean.cpu().numpy()

    def score(pred):
        s = {}
        for r in range(R):
            s[r] = dict(all=r2(pred[:, :, r], cl[:, :, r], model.obs_mask[r].cpu().numpy()),
                        held_in=r2(pred[:, :, r], cl[:, :, r], hin[r]),
                        held_out=r2(pred[:, :, r], cl[:, :, r], hout[r]),
                        forecast=r2(pred[:, ic_bins:, r], cl[:, ic_bins:, r], model.obs_mask[r].cpu().numpy()))
        return s

    pred = predict(model, obs, inp, held_in)
    out = dict(r2_clean=score(pred))
    if lik == "poisson":
        bps = {}
        for r in range(R):
            m = hout[r] > 0
            y, lam = ob[:, :, r][..., m], np.clip(pred[:, :, r][..., m], 1e-8, None)
            lam0 = np.broadcast_to(y.mean((0, 1), keepdims=True).clip(1e-8), y.shape)
            ll = (y * np.log(lam) - lam).sum() - (y * np.log(lam0) - lam0).sum()
            bps[r] = float(ll / (y.sum() * np.log(2)))
        out["bps_heldout"] = bps
    else:
        out["r2_obs"] = {r: r2(pred[:, :, r], ob[:, :, r], model.obs_mask[r].cpu().numpy()) for r in range(R)}
    abl = {}
    if model.use_comm:
        for c in range(model.C):
            cm = torch.ones(model.C, device=dev); cm[c] = 0
            p = predict(model, obs, inp, held_in, cm)
            key = f"{model.src[c].item()}->{model.tgt[c].item()}"
            abl[key] = {r: r2(p[:, :, r], cl[:, :, r], model.obs_mask[r].cpu().numpy()) for r in range(R)}
        p = predict(model, obs, inp, held_in, torch.zeros(model.C, device=dev))
        abl["all"] = {r: r2(p[:, :, r], cl[:, :, r], model.obs_mask[r].cpu().numpy()) for r in range(R)}
    out["ablate"] = abl
    if model.vi:
        with torch.no_grad():
            kl = model(obs, inp, held_in)["kl"]                       # [B,R] nats, posterior vs learned prior
        out["kl_nats"] = {r: float(kl[:, r].mean()) for r in range(R)}
        # calibration: spread of posterior-sample predictions vs actual error, per region
        with torch.no_grad():
            S = torch.stack([model.rate(model(obs, inp, held_in, sample=True)["y"]) for _ in range(20)])
        mean, sd = S.mean(0), S.std(0)
        err = (mean - clean).abs()
        out["calib"] = {r: dict(mean_post_sd=float(sd[:, :, r][..., model.obs_mask[r] > 0].mean()),
                                mean_abs_err=float(err[:, :, r][..., model.obs_mask[r] > 0].mean()),
                                corr_sd_err=float(np.corrcoef(sd[:, :, r][..., model.obs_mask[r] > 0].flatten().cpu(),
                                                              err[:, :, r][..., model.obs_mask[r] > 0].flatten().cpu())[0, 1]))
                        for r in range(R)}
    return out


def main(argv=None):
    a = get_args(argv)
    if a.yoto:
        a.msg_ib, a.beta_u = 1.0, 1.0       # multipliers (warm-up); the per-trial prices come from the box
    name = a.name or (f"{a.tag}_{a.data}_{a.mode}{'_vi' if a.vi else ''}{'' if a.msg == 'gated' else '_' + a.msg}{f'_u{a.u_inf}' if a.u_inf else ''}{f'_cd{a.cd}' if a.cd else ''}{'_yoto' if a.yoto else ''}{'_nocomm' if a.no_comm else ''}_s{a.seed}"
                      + (f"_n{a.n_train}" if a.n_train else ""))
    out_dir = os.path.join(RUNS, name)
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    d = synth.load(a.data)
    if a.msg_delay < 0:                                     # documented delay of the dataset (IRCB: 0 relay, 1 DM, 6 CTS)
        a.msg_delay = int(d["meta"]["message_delay"])
        if a.msg_delay == 0:
            a.msg_lag = 0
    lik, sp = d["meta"]["likelihood"], d["meta"]["splits"]
    obs_np, clean_np = pack(d)
    obs, clean = torch.tensor(obs_np, device=dev), torch.tensor(clean_np, device=dev)
    inp = torch.tensor(d["inp"], device=dev)
    if a.no_task_inp:
        inp = torch.zeros_like(inp)
    obs_dims = [o.shape[-1] for o in d["obs"]]
    R = len(obs_dims)

    model = MRgnODE(obs_dims, inp.shape[-1], mode=a.mode, d=a.d, comm_dim=a.comm_dim, hidden=a.hidden,
                    ic_bins=a.ic_bins, likelihood=lik, use_comm=not a.no_comm,
                    ic_noise=a.ic_noise, enc_drop=a.enc_drop, vi=bool(a.vi),
                    msg=a.msg, msg_ib=a.msg_ib, tau_k=a.tau_k, u_inf=a.u_inf, u_enc=a.u_enc, u_prior=a.u_prior, u_tau=a.u_tau,
                    price_dim=2 if a.yoto else 0, msg_prior=a.msg_prior, msg_lag=a.msg_lag, msg_delay=a.msg_delay, u_shared=a.u_shared, s_enc=a.s_enc, beta_s=a.beta_s).to(dev)
    model.n_samp = a.n_samp
    beta_t = torch.zeros((), device=dev)                    # KL weight, warmed up in place (graph-safe)
    s_true = torch.zeros((), device=dev)                    # per-batch true objective (shared input at price 1)
    ib_t = torch.zeros((), device=dev)                      # message-info weight, same warm-up
    bu_t = torch.zeros((), device=dev)                      # inferred-input KL weight, same warm-up
    kl_norm = obs.shape[1] * sum(obs_dims)                  # ELBO per observed entry, same scale as the NLL
    rng = np.random.default_rng(1234)                      # same held-out neurons for every run
    if a.init_bias:
        with torch.no_grad():
            mu = obs[torch.tensor(sp["train"], device=dev)].mean((0, 1))              # [R, nmax]
            model.read[1].b[:, 0] = torch.log(mu.clamp_min(1e-3)) if lik == "poisson" else mu
            if a.msg == "rate" and lik == "poisson":
                model.rate_scale.copy_(1.0 / mu.clamp_min(1e-3))
    held_in = model.obs_mask.clone()
    for r, n in enumerate(obs_dims):
        ho = d["meta"].get("held_out_idx")                  # IRCB: the benchmark's own held-out neurons
        held_in[r, ho[r] if ho else rng.choice(n, int(round(a.heldout * n)), replace=False)] = 0

    tr = torch.tensor(sp["train"][:a.n_train] if a.n_train else sp["train"], device=dev)
    cm_all = torch.ones(len(obs), model.C, device=dev)                    # per-trial channel mask (perturbation trials)
    if a.pert_train:
        ps, pf = a.pert_train.split(":"); ps = int(ps)
        z = np.load(os.path.join(synth.SYNTH, f"{a.data}_silence{ps}.npz"))
        pt = np.random.default_rng(99).choice(tr.cpu().numpy(), int(float(pf) * len(tr)), replace=False)
        for r in range(R):
            obs[pt, :, r, :obs_dims[r]] = torch.tensor(z[f"obs_{r}"][pt], device=dev)
        cm_all[torch.tensor(pt, device=dev)[:, None], (model.src == ps).nonzero()[:, 0][None]] = 0
        print(f"perturbation training: {len(pt)} train trials with region {ps} silenced", flush=True)
    va, te = torch.tensor(sp["val"], device=dev), torch.tensor(sp["test"], device=dev)
    use_graph = dev.type == "cuda" and not a.no_graph
    lr_t = torch.tensor(a.lr, device=dev) if use_graph else a.lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr_t, weight_decay=a.wd, capturable=use_graph)
    bs = min(a.bs, len(tr))
    s_obs, s_inp, s_cm = obs[tr[:bs]].clone(), inp[tr[:bs]].clone(), cm_all[tr[:bs]].clone()   # static graph buffers

    if a.yoto:
        plo = torch.tensor([float(a.lbu.split(",")[0]), float(a.lbm.split(",")[0])], device=dev)
        phi_ = torch.tensor([float(a.lbu.split(",")[1]), float(a.lbm.split(",")[1])], device=dev)

    def train_step():
        price, wu, wm = None, 1.0, 1.0
        if a.yoto:                      # per-trial prices: log10 beta ~ U(box); model sees them scaled to [-1,1]
            lp = plo + (phi_ - plo) * torch.rand(s_obs.shape[0], 2, device=dev)
            price = 2 * (lp - plo) / (phi_ - plo) - 1
            wu, wm = 10 ** lp[:, 0], 10 ** lp[:, 1]
        if a.cd > 0:
            keep = (torch.rand_like(s_obs) >= a.cd).float() if a.cd_unit == "entry" else \
                (torch.rand_like(s_obs[:, :1]) >= a.cd).float().expand_as(s_obs).contiguous()
            o = model(s_obs, s_inp, held_in, s_cm, cd_mask=keep / (1 - a.cd), price=price)
            lm = (model.obs_mask - held_in)[None, None] + held_in[None, None] * (1 - keep)
            loss = model.loss(o["y"], s_obs, lm)
        else:
            o = model(s_obs, s_inp, held_in, s_cm, price=price)
            loss = model.loss(o["y"], s_obs)
        if model.vi:
            kl = o["kl"].sum(1).mean() / kl_norm
            loss = loss + beta_t * kl
        if "kl_u" in o:
            loss = loss + bu_t * (wu * o["kl_u"].sum(1)).mean() / kl_norm
        if "kl_s" in o:   # true (beta_s = 1) objective, for the lexicographic controller
            s_true.copy_((loss - (model.beta_s - 1) * bu_t * o["kl_s"].mean() / kl_norm).detach())
        if "msg_nats" in o:
            loss = loss + ib_t * (wm * o["msg_nats"].sum(1)).mean() / kl_norm
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, foreach=True)
        opt.step()
        return loss

    if use_graph:   # whole-step CUDA graph: removes the per-op Python/launch overhead of the time loop
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                opt.zero_grad(set_to_none=True); train_step()
        torch.cuda.current_stream().wait_stream(st)
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            s_loss = train_step()
    plateau, bad = 1e9, 0
    cfg = vars(a) | dict(name=name, n_params=sum(p.numel() for p in model.parameters()), likelihood=lik)
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    log = open(os.path.join(out_dir, "log.jsonl"), "w")
    print(f"[{name}] params {cfg['n_params']}  train {len(tr)}  T {obs.shape[1]}  R {R}", flush=True)

    best, best_ep, t0 = 1e9, 0, time.time()
    j_best = 1e9
    for ep in range(a.epochs):
        model.train()
        if a.vi:
            beta_t.fill_(a.beta * min(1.0, ep / max(1, a.kl_warm)))
        ib_t.fill_(a.msg_ib * min(1.0, ep / max(1, a.kl_warm)))
        bu_t.fill_(a.beta_u * min(1.0, ep / max(1, a.kl_warm)))
        perm = tr[torch.randperm(len(tr), device=dev)]
        tl, nb, tj = torch.zeros((), device=dev), 0, torch.zeros((), device=dev)
        for i in range(0, len(perm) - bs + 1, bs):                    # fixed-size batches (graph needs static shapes)
            b = perm[i:i + bs]
            s_obs.copy_(obs[b]); s_inp.copy_(inp[b]); s_cm.copy_(cm_all[b])
            if use_graph:
                graph.replay(); tl += s_loss.detach()
            else:
                opt.zero_grad(set_to_none=True); tl += train_step().detach()
            tj += s_true
            nb += 1
        model.eval()
        with torch.no_grad():
            vmask = None if a.select == "all" else model.obs_mask - held_in
            if a.yoto:   # mean over 5 prices spread over the box (centre + 4 inner corners)
                vl = float(np.mean([model.loss(model(obs[va], inp[va], held_in, price=torch.tensor(pv, device=dev)[None].expand(len(va), 2))["y"],
                                               obs[va], vmask).item()
                                    for pv in [(0., 0.), (-.6, -.6), (-.6, .6), (.6, -.6), (.6, .6)]]))
            else:
                vl = model.loss(model(obs[va], inp[va], held_in)["y"], obs[va], vmask).item()
        if vl < plateau - 1e-5:                                       # ReduceLROnPlateau(0.5, patience 15), in place
            plateau, bad = vl, 0
        else:
            bad += 1
            if bad > 15:
                g0 = opt.param_groups[0]
                g0["lr"].mul_(0.5) if use_graph else g0.__setitem__("lr", g0["lr"] * 0.5)
                bad = 0
        lr_now = float(opt.param_groups[0]["lr"])
        rec = dict(ep=ep, train=tl.item() / nb, val=vl, lr=lr_now, t=time.time() - t0)
        if a.s_geco > 0 and ep >= a.kl_warm:   # lexicographic Occam controller on the shared-input price
            J = tj.item() / nb
            j_best = min(j_best, J) if ep > a.kl_warm else J
            if ep >= a.kl_warm + 10:
                dl = a.s_geco / kl_norm                                    # tolerance per entry
                model.beta_s.mul_(float(np.exp(a.geco_lr * np.clip((dl - (J - j_best)) / dl, -3, 1)))).clamp_(1.0, 100.0)
            rec.update(J=J, beta_s=float(model.beta_s))
        if ep % 20 == 0:
            p = predict(model, obs[va], inp[va], held_in)
            rec["val_r2_clean"] = [r2(p[:, :, r], clean_np[sp["val"]][:, :, r], model.obs_mask[r].cpu().numpy()) for r in range(R)]
        log.write(json.dumps(rec) + "\n"); log.flush()
        if vl < best - 1e-5 and (not (a.vi or a.msg_ib or a.u_inf) or ep >= a.kl_warm):   # no selection during KL warm-up
            best, best_ep = vl, ep
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        elif a.s_geco > 0 and ep >= a.kl_warm:     # lexicographic run: keep the latest state (ties do not improve val)
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        if ep % 20 == 0 or ep == a.epochs - 1:
            el = time.time() - t0
            eta = el / (ep + 1) * (min(a.epochs, best_ep + a.patience + 1) - ep - 1)
            print(f"[{name}] ep {ep:4d} train {rec['train']:.5f} val {vl:.5f} best@{best_ep} " + (f"beta_s {float(model.beta_s):.2f} " if a.s_geco else "") +
                  f"r2val {[round(x, 3) for x in rec.get('val_r2_clean', [])]} {el/(ep+1):.2f}s/ep ETA<= {eta/60:.1f}m", flush=True)
        if ep - max(best_ep, a.kl_warm if (a.vi or a.msg_ib or a.u_inf) else 0) > a.patience:
            break

    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt")))
    model.eval()
    met = evaluate(model, obs[te], clean[te], inp[te], held_in, lik, a.ic_bins)
    if a.u_inf:
        met.update(input_metrics(model, obs[te], inp[te], held_in, d, sp["test"], kl_norm))
    if model.use_comm:
        tl_np = sp["test"]
        met.update(message_metrics(model, obs[te], inp[te], held_in,
                                   {k: v[tl_np] for k, v in d["gt_comm"].items()}, kl_norm))
    met.update(best_epoch=best_ep, epochs_run=ep + 1, train_time_s=time.time() - t0, best_val=best)
    json.dump(met, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
    s = met["r2_clean"]
    print(f"[{name}] DONE {met['train_time_s']/60:.1f}m  test r2_clean " +
          " ".join(f"r{r}:{s[r]['all']:.3f}(out {s[r]['held_out']:.3f})" for r in s) +
          ("  ablate-all " + " ".join(f"r{r}:{v:.3f}" for r, v in met["ablate"]["all"].items()) if met["ablate"] else ""),
          flush=True)
    return met


if __name__ == "__main__":
    main()
