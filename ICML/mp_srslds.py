"""Multi-population recurrent switching LDS (mp-srSLDS; Glaser et al. 2020) baseline (2026-12-24), built on
lindermanlab/ssm (env D:/mr-gnODE/ICML/envs/ssm). Each area gets its own block of D_r latents; the emission matrix
is block-diagonal (area r's neurons read only area r's latents); the switching dynamics x_{t+1} = A_z x_t + b_z +
V_z u_t are full, so the off-diagonal blocks A_z[i, j] are the communication from area j to area i.
Recurrent transitions (z depends on x). Inputs, as in the MR-LFADS comparison, are the known task inputs given
to the dynamics (all inputs to all areas); IRCB train files carry no inputs, so there M = 0. No tuning sweep
(the paper tuned with TPE); one fixed config per dataset family, stated below.

  <ssm env python> mp_srslds.py toy  [mrnn_common ...]   -> runs/mpslds_toy_<net>.json
      per target i: reliance = test one-step-prediction R^2 lost when every A[i, j != i] is zeroed, divided by the
      full R^2 (analogue of ours; truth 0, 0, .74, .89, 1.0); pair score = mean ||A[i,j] x_j||
  <ssm env python> mp_srslds.py ircb [cts_dm_1 ...]      -> official IRCB evaluator; runs/mpslds_ircb_<task>.json
      pathway j->i = A[i,j] x_j(t) (target latent space), timing "emitted"; activity = C x + d
"""
import os, sys, json, time
import numpy as np
import numpy.random as npr
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import types
sys.modules["torch"] = types.ModuleType("torch")    # synth/ircb_convert import torch at top but never use it here;
import synth, ircb_convert                          # stub it for these imports only, then remove it (scipy probes torch)
del sys.modules["torch"]
import ssm
from ssm.emissions import GaussianEmissions, PoissonEmissions
from ssm.regression import fit_linear_regression

RUNS = "D:/mr-gnODE/ICML/runs"
TOY = dict(D_r=4, K=2, iters=20, n_train=300)         # toy nets: comm_dim 4 like ours
IRC = dict(D_r=8, K=2, iters=20, n_train=200)         # IRCB: 300 train trials (Laplace-EM is a per-trial loop)


class _Block:
    """block-diagonal C, no emission inputs (Fs = 0): set self.blocks = list of (neuron slice, latent slice)."""
    def _mask(self):
        m = np.zeros((self.N, self.D))
        for ns, ls in self.blocks:
            m[ns, ls] = 1.0
        return m

    @property
    def Cs(self):
        return self._Cs

    @Cs.setter
    def Cs(self, value):
        self._Cs = value * self._mask()[None]

    @property
    def Fs(self):
        return self._Fs

    @Fs.setter
    def Fs(self, value):
        self._Fs = value * 0.0

    def _block_pca(self, yhats):
        Y = np.vstack(yhats); C = np.zeros((self.N, self.D)); d = Y.mean(0); nv = np.ones(self.N)
        for ns, ls in self.blocks:
            Z = Y[:, ns] - d[ns]
            u, s, vt = np.linalg.svd(Z, full_matrices=False)
            k = ls.stop - ls.start
            C[ns, ls] = (vt[:k].T * s[:k] / np.sqrt(len(Z)))
            nv[ns] = max(((Z - (u[:, :k] * s[:k]) @ vt[:k]) ** 2).mean(), 1e-4)
        self.Cs = C[None]; self.ds = d[None]
        return nv


class BlockGaussian(_Block, GaussianEmissions):
    def initialize(self, datas, inputs=None, masks=None, tags=None):
        nv = self._block_pca(datas)
        self.inv_etas[:, ...] = np.log(nv)

    def m_step(self, discrete_expectations, continuous_expectations, datas, inputs, masks, tags, **kw):
        """exact per-area regression of area r's neurons on area r's latents (block-constrained M-step)."""
        C = np.zeros((self.N, self.D)); d = np.zeros(self.N); ie = np.zeros(self.N)
        for ns, ls in self.blocks:
            k = ls.stop - ls.start
            W, b, S = fit_linear_regression([x[:, ls] for x in continuous_expectations], [y[:, ns] for y in datas],
                                            prior_ExxT=1e-4 * np.eye(k + 1), prior_ExyT=np.zeros((k + 1, ns.stop - ns.start)))
            C[ns, ls] = W; d[ns] = b; ie[ns] = np.log(np.diag(S))
        self.Cs = C[None]; self.ds = d[None]; self.inv_etas = ie[None]


class BlockPoisson(_Block, PoissonEmissions):
    def initialize(self, datas, inputs=None, masks=None, tags=None):
        sm = [gaussian_filter1d(y.astype(float), 2.0, axis=0) for y in datas]
        self._block_pca([self.link(np.clip(s, .05, np.inf)) for s in sm])


def build(N_per, D_r, K, M, poisson):
    R = len(N_per); N, D = sum(N_per), R * D_r
    off = np.cumsum([0] + list(N_per))
    blocks = [(slice(off[r], off[r + 1]), slice(r * D_r, (r + 1) * D_r)) for r in range(R)]
    cls = BlockPoisson if poisson else BlockGaussian
    em = cls.__new__(cls); em.blocks = blocks
    if poisson:
        cls.__init__(em, N, K, D, M=M, link="softplus")
    else:
        cls.__init__(em, N, K, D, M=M)
    model = ssm.SLDS(N, K, D, M=M, transitions="recurrent", dynamics="gaussian", emissions=em)
    return model, blocks


def fit(model, datas, inputs, iters, tag):
    t0 = time.time()
    elbos, _ = model.fit(datas, inputs=inputs, method="laplace_em", variational_posterior="structured_meanfield",
                         num_iters=iters, initialize=True, num_init_iters=10, alpha=0.5, verbose=2)
    print(f"  {tag}: fit {iters} iters in {(time.time() - t0) / 60:.1f} min, final elbo {elbos[-1]:.4g}", flush=True)
    return elbos


def val_elbo(model, datas, inputs, iters=15):
    """held-out ELBO per trial-bin (Laplace-EM posterior on validation trials; model parameters fixed) - the
    tuning objective (data only, never the ground truth)."""
    el, _ = model.approximate_posterior(datas, inputs=inputs, method="laplace_em",
                                        variational_posterior="structured_meanfield", num_iters=iters, verbose=0)
    return float(el[-1] / sum(len(x) for x in datas))


def posterior(model, datas, inputs, iters=15):
    _, post = model.approximate_posterior(datas, inputs=inputs, method="laplace_em",
                                          variational_posterior="structured_meanfield", num_iters=iters, verbose=0)
    xs = post.mean_continuous_states
    Ez = [e[0] for e in post.discrete_expectations]
    return xs, Ez


def drive(model, x, Ez, u, cut_cross=None, D_r=None):
    """one-step drive sum_k Ez[t,k] (A_k x_t + b_k + V_k u_t), optionally with off-diagonal blocks zeroed."""
    A, b, V = model.dynamics.As.copy(), model.dynamics.bs, model.dynamics.Vs
    if cut_cross is not None:
        i = cut_cross
        for j in range(A.shape[1] // D_r):
            if j != i:
                A[:, i * D_r:(i + 1) * D_r, j * D_r:(j + 1) * D_r] = 0.0
    nx = np.einsum("kde,te->tkd", A, x) + b[None] + (np.einsum("kdm,tm->tkd", V, u) if u.shape[1] else 0.0)
    return np.einsum("tk,tkd->td", Ez, nx)


def rates(model, x, u):
    f = model.emissions.forward(x, u, None)[:, 0, :]
    return model.emissions.mean(f) if hasattr(model.emissions, "mean") else f      # Gaussian: identity


# ---------------------------------------------------------------- toy nets
def toy(name, cfg=None):
    cfg = cfg or TOY
    d = synth.load(name); m = d["meta"]; poisson = m["likelihood"] == "poisson"
    tr, te = np.array(m["splits"]["train"])[: cfg["n_train"]], np.array(m["splits"]["test"])
    va = np.array(m["splits"]["val"])[:100]
    Y = np.concatenate([o for o in d["obs"]], -1)
    Y = Y.astype(int) if poisson else Y.astype(float)
    U = d["inp"].reshape(len(Y), Y.shape[1], -1).astype(float)
    N_per = [o.shape[-1] for o in d["obs"]]; R = len(N_per); D_r = cfg["D_r"]
    npr.seed(0)
    model, blocks = build(N_per, D_r, cfg["K"], U.shape[-1], poisson)
    fit(model, [Y[i] for i in tr], [U[i] for i in tr], cfg["iters"], name)
    ve = val_elbo(model, [Y[i] for i in va], [U[i] for i in va])
    xs, Ez = posterior(model, [Y[i] for i in te], [U[i] for i in te])
    Ysm = [gaussian_filter1d(Y[i].astype(float), 2.0, axis=0) if poisson else Y[i] for i in te]
    graph = {tuple(e) for e in m["graph"]}
    out = dict(targets=[], pairs=[], val_elbo=ve, config=cfg)
    # fit quality of the smoothed posterior
    P = np.vstack([rates(model, x, U[i]) for x, i in zip(xs, te)]); Yv = np.vstack(Ysm)
    for i, (ns, ls) in enumerate(blocks):
        def r2_onestep(cut):
            Ps, Ts = [], []
            for x, z, k, ysm in zip(xs, Ez, te, Ysm):
                nx = drive(model, x[:-1], z[:-1], U[k][:-1], cut_cross=i if cut else None, D_r=D_r)
                Ps.append(rates(model, nx, U[k][1:])[:, ns]); Ts.append(ysm[1:, ns])
            Pp, Tt = np.vstack(Ps), np.vstack(Ts)
            return 1 - ((Pp - Tt) ** 2).sum() / ((Tt - Tt.mean(0)) ** 2).sum()
        full, cut = r2_onestep(False), r2_onestep(True)
        Yi, Pi = Yv[:, ns], P[:, ns]
        out["targets"].append(dict(target=i, fit_r2=float(1 - ((Pi - Yi) ** 2).sum() / ((Yi - Yi.mean(0)) ** 2).sum()),
                                   onestep_r2=float(full), onestep_r2_cut=float(cut), reliance=float((full - cut) / full)))
        for j in range(R):
            if j == i:
                continue
            nrm = np.mean([np.linalg.norm(np.einsum("tk,kde,te->td", z, model.dynamics.As[:, ls, j * D_r:(j + 1) * D_r],
                                                    x[:, j * D_r:(j + 1) * D_r]), axis=1).mean() for x, z in zip(xs, Ez)])
            out["pairs"].append(dict(src=j, tgt=i, true=(j, i) in graph, msg_norm=float(nrm)))
    out["mean_reliance"] = float(np.mean([t["reliance"] for t in out["targets"]]))
    tn = [p["msg_norm"] for p in out["pairs"] if p["true"]]; an = [p["msg_norm"] for p in out["pairs"] if not p["true"]]
    print(f"{name:12s} mp-srSLDS reliance {out['mean_reliance']:+.3f} "
          f"(per target {[round(t['reliance'], 3) for t in out['targets']]}), fit R2 "
          f"{[round(t['fit_r2'], 3) for t in out['targets']]}, msg norm true {np.mean(tn) if tn else float('nan'):.3f} "
          f"absent {np.mean(an) if an else float('nan'):.3f}", flush=True)
    return out


# ---------------------------------------------------------------- IRCB
def ircb(task, cfg=None, out_dir=RUNS):
    cfg = cfg or IRC
    from ircb_baselines import mods
    from ircb_convert import DATA, FOLDERS
    eio, layouts, save_predictions, evaluate_file, EvalOptions = mods()
    trh, _ = eio.load_h5(os.path.join(DATA, FOLDERS[task], "train.h5"))
    tp = os.path.join(DATA, FOLDERS[task], "test.h5"); teh, _ = eio.load_h5(tp)
    areas = eio.area_names(teh)
    trall = np.concatenate([np.asarray(trh[f"area-{a}"], float) for a in areas], -1)
    tr, va = trall[: cfg["n_train"]], trall[cfg["n_train"]: cfg["n_train"] + 100]
    te = np.concatenate([np.asarray(teh[f"area-{a}"], float) for a in areas], -1)
    N_per = [np.asarray(teh[f"area-{a}"]).shape[-1] for a in areas]; D_r = cfg["D_r"]
    npr.seed(0)
    model, blocks = build(N_per, D_r, cfg["K"], 0, False)
    U0 = lambda Y: [np.zeros((len(y), 0)) for y in Y]
    fit(model, list(tr), U0(tr), cfg["iters"], task)
    ve = val_elbo(model, list(va), U0(va))
    xs, Ez = posterior(model, list(te), U0(te))
    B, T = te.shape[:2]
    act, pw = {}, {}
    for i, (a, (ns, ls)) in enumerate(zip(areas, blocks)):
        act[a] = np.stack([rates(model, x, np.zeros((T, 0)))[:, ns] for x in xs]).astype(np.float32)
        for j, b in enumerate(areas):
            if j != i:
                pw[(b, a)] = np.stack([np.einsum("tk,kde,te->td", z, model.dynamics.As[:, ls, j * D_r:(j + 1) * D_r],
                                                 x[:, j * D_r:(j + 1) * D_r]) for x, z in zip(xs, Ez)]).astype(np.float32)
    tag = "" if out_dir == RUNS else f"_D{cfg['D_r']}_K{cfg['K']}"
    f = save_predictions(os.path.join(out_dir, f"mpslds_ircb_{task}{tag}.h5"), act, pathways=pw, timing="emitted")
    sc = {f"{s.name}|{s.metric}": float(s.value) for s in evaluate_file(tp, f, EvalOptions())}
    keys = ["all|activity r2", "communication|communication fidelity", "communication|communication specificity",
            "communication|norm effectome", "communication|norm effectome pearson"]
    print(f"{task:15s} mp-srSLDS " + "  ".join(f"{k.split('|')[1]} {sc.get(k, np.nan):+.3f}" for k in keys), flush=True)
    json.dump(dict(scores=sc, config=cfg, val_elbo=ve), open(os.path.join(out_dir, f"mpslds_ircb_{task}{tag}.json"), "w"), indent=1)


TUNE = os.path.join(RUNS, "mpslds_tune")


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode in ("tune_toy", "tune_ircb"):           # one grid point: <net|task> <D_r> <K>
        os.makedirs(TUNE, exist_ok=True)
        n, D_r, K = args[0], int(args[1]), int(args[2])
        if mode == "tune_ircb":
            ircb(n, dict(IRC, D_r=D_r, K=K), out_dir=TUNE)
        else:
            r = toy(n, dict(TOY, D_r=D_r, K=K))
            json.dump(dict(config=r["config"], result=r), open(os.path.join(TUNE, f"toy_{n}_D{D_r}_K{K}.json"), "w"), indent=1)
        return
    if mode == "ircb":
        for t in args or ["cts_dm_1", "cts_ctxt_dm_1", "cts_dly_go", "cts_dms", "delayed_memory"]:
            ircb(t)
    else:
        out = {}
        for n in args or ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm", "relay_n05"]:
            out[n] = toy(n)
            json.dump(dict(config=TOY, result=out[n]), open(os.path.join(RUNS, f"mpslds_toy_{n}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
