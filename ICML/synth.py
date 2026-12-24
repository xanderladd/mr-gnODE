"""Synthetic datasets with known ground truth for step 0 (and later steps).

Every dataset is saved as one .npz under paths.SYNTH with:
  obs     : list of [N, T, n_r]   observed activity per region (noisy states or spike counts)
  clean   : list of [N, T, n_r]   noise-free target (GT states or GT rates per bin)
  inp     : [N, T, R, U]          external (task) inputs per region; zeros where a region gets none
  gt_comm : dict of [N, T, k]     ground-truth messages per directed pair "s->t"
  meta    : likelihood ('gaussian' | 'poisson'), region names, true graph, splits

Datasets
  evmotor            the workshop ground truth: LSTM evidence region -> 1-D message -> LSTM motor region
                     (cache/decision_motor_rnn). Observations = LSTM hidden states + N(0, 0.025^2).
  mrnn_<variant>     3-region rate RNN, Poisson spikes, low-rank links.
                     comm   : u -> A, A -> B -> C (rank 2 each), no reverse links
                     nocomm : no links; every region gets its own known input
                     common : no links; own known inputs + an UNOBSERVED shared 2-D OU drive into all regions
                     chain  : as comm, but B also gets its own known input pulses, so the B->C message carries
                              content A does not have (makes A->C vs B->C attribution identifiable)
"""
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO, SYNTH


def splits(n, seed=0, frac=(0.67, 0.165)):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return dict(train=idx[:a].tolist(), val=idx[a:b].tolist(), test=idx[b:].tolist())


def save(name, obs, clean, inp, gt_comm, meta, extra=None):
    path = os.path.join(SYNTH, name + ".npz")
    arrs = {f"obs_{i}": o.astype(np.float32) for i, o in enumerate(obs)}
    arrs.update({f"clean_{i}": c.astype(np.float32) for i, c in enumerate(clean)})
    arrs.update({f"comm_{k.replace('->', '_to_')}": v.astype(np.float32) for k, v in gt_comm.items()})
    arrs["inp"] = inp.astype(np.float32)
    arrs.update({k: v.astype(np.float32) for k, v in (extra or {}).items()})
    meta.setdefault("splits", splits(inp.shape[0]))          # IRCB conversions keep the released splits
    np.savez_compressed(path, meta=json.dumps(meta), **arrs)
    print("saved", path, {k: v.shape for k, v in arrs.items()})
    return path


def load(name):
    z = np.load(os.path.join(SYNTH, name + ".npz"))
    meta = json.loads(str(z["meta"]))
    R = len(meta["regions"])
    d = dict(meta=meta, inp=z["inp"],
             obs=[z[f"obs_{i}"] for i in range(R)], clean=[z[f"clean_{i}"] for i in range(R)],
             gt_comm={k[5:].replace("_to_", "->"): z[k] for k in z.files if k.startswith("comm_")})
    if "drive" in z.files:
        d["drive"] = z["drive"]
    return d


# ----------------------------------------------------------------------------- evidence -> motor
def make_evmotor(n_trials=1500, noise=0.025, seed=0, silence=None):
    sys.path.insert(0, REPO)
    import utils as U
    from models.motor_rnn import MultiRegionRNN
    dev = U.device
    gt = MultiRegionRNN(64, 64).to(dev)
    gt.load_state_dict(torch.load(os.path.join(REPO, "cache/decision_motor_rnn/model.pt"), map_location=dev))
    gt.eval()
    if silence == 0:   # perturbation: the evidence -> motor message is zeroed (same seed: same task and initial states)
        gt.communication.register_forward_hook(lambda mod, i, o: o * 0)
    torch.manual_seed(seed)
    with torch.no_grad():
        # same task generator and defaults the workshop used via extract_trajectories (coherence .8, noise .5)
        task = U.generate_task_data(n_trials, 30)
        out = gt(task["evidence"])
    ev, mo = out["evidence_states"].cpu().numpy(), out["motor_states"].cpu().numpy()
    if silence is not None:
        path = os.path.join(SYNTH, f"evmotor_silence{silence}.npz")
        np.savez_compressed(path, clean_0=ev.astype(np.float32), clean_1=mo.astype(np.float32))
        print("saved", path); return path
    rng = np.random.default_rng(seed)
    obs = [ev + noise * rng.standard_normal(ev.shape), mo + noise * rng.standard_normal(mo.shape)]
    inp = np.zeros((n_trials, 30, 2, 2), np.float32)
    inp[:, :, 0, :] = task["evidence"].cpu().numpy()            # evidence -> region 0 only
    meta = dict(likelihood="gaussian", regions=["evidence", "motor"], graph=[[0, 1]],
                bin_s=0.01, noise=noise, targets=task["targets"].cpu().numpy().tolist(),
                note="motor LSTM also integrates its own position (internal feedback, not an external input)")
    return save("evmotor", obs, [ev, mo], inp, {"0->1": out["communication"].cpu().numpy()}, meta)


# ----------------------------------------------------------------------------- multi-region rate RNN
def mrnn_params(variant, n=64, R=3, rank=2, g=0.9, comm_gain=2.0, seed=0):
    """the generator's parameters (deterministic in seed; identical across variants except which links exist)."""
    rng = np.random.default_rng(seed)               # connectivity identical across variants
    J = [g * rng.standard_normal((n, n)) / np.sqrt(n) for _ in range(R)]
    m = rng.standard_normal((n, 1)); J[0] = J[0] + 0.9 * (m @ m.T) / n      # slow mode in A
    links = {(0, 1): None, (1, 2): None} if variant in ("comm", "chain") else {}
    for (s, t) in [(0, 1), (1, 2)]:
        Uu, Vv = rng.standard_normal((n, rank)), rng.standard_normal((n, rank))
        if (s, t) in links:
            links[(s, t)] = (comm_gain * Uu / np.sqrt(rank), Vv / np.sqrt(n))
    Bin = [rng.standard_normal((n, 2)) for _ in range(R)]
    Bz = [rng.standard_normal((n, 2)) for _ in range(R)]
    C = [0.8 * rng.standard_normal((n, n)) / np.sqrt(n) for _ in range(R)]
    return J, links, Bin, Bz, C


def make_mrnn(variant="comm", n_trials=1500, n=64, R=3, T=60, sub=10, rank=2, g=0.9,
              comm_gain=2.0, proc_noise=0.05, base_hz=15.0, seed=0, silence=None, drive_tau=100.0, name=None):
    """Rate RNN, 1 ms Euler steps (tau = 10 ms), binned to 10 ms. Spikes ~ Poisson(rate * 0.01 s)."""
    dt_tau = 0.1
    J, links, Bin, Bz, C = mrnn_params(variant, n, R, rank, g, comm_gain, seed)
    b = np.log(base_hz)

    rng = np.random.default_rng(seed + 1 + {"comm": 0, "nocomm": 100, "common": 200, "chain": 300}[variant])
    S = T * sub

    def pulses():
        u = np.zeros((n_trials, S, 2))
        for i in range(n_trials):
            for _ in range(rng.poisson(3)):
                t0, ch = rng.integers(0, S - 50), rng.integers(2)
                u[i, t0:t0 + 50, ch] += rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
        return u
    gets_u = {"comm": [0], "chain": [0, 1]}.get(variant, list(range(R)))
    u = [pulses() if r in gets_u else np.zeros((n_trials, S, 2)) for r in range(R)]
    z = np.zeros((n_trials, S, 2))
    if variant == "common":
        a = np.exp(-1 / drive_tau)               # common-drive time constant (1-ms steps)
        for t in range(1, S):
            z[:, t] = a * z[:, t - 1] + np.sqrt(1 - a * a) * rng.standard_normal((n_trials, 2))
        z *= 1.5

    x = [0.5 * rng.standard_normal((n_trials, n)) for _ in range(R)]
    X = [np.zeros((n_trials, S, n)) for _ in range(R)]
    msg = {f"{s}->{t}": np.zeros((n_trials, S, rank)) for (s, t) in links}
    for t in range(S):
        phi = [np.tanh(xx) for xx in x]
        new = []
        for r in range(R):
            drive = phi[r] @ J[r].T + u[r][:, t] @ Bin[r].T + z[:, t] @ Bz[r].T
            for (s, tt), (Uu, Vv) in links.items():
                if tt == r:
                    mm = phi[s] @ Vv                        # message = low-rank readout of source rates
                    if silence is not None and s == silence:
                        mm = 0 * mm                         # perturbation: source region's output silenced
                    msg[f"{s}->{tt}"][:, t] = mm
                    drive = drive + mm @ Uu.T
            new.append(x[r] + dt_tau * (-x[r] + drive) + proc_noise * np.sqrt(dt_tau) * rng.standard_normal(x[r].shape))
        x = new
        for r in range(R):
            X[r][:, t] = x[r]
    # bin: rates at bin resolution = mean over sub-steps
    def binm(a): return a.reshape(n_trials, T, sub, -1).mean(2)
    rates = [np.exp(np.clip(np.tanh(binm(X[r])) @ C[r].T + b, -10, 6)) * 0.01 for r in range(R)]  # expected counts/bin
    spikes = [rng.poisson(lam).astype(np.float32) for lam in rates]
    inp = np.stack([binm(u[r]) for r in range(R)], 2)
    meta = dict(likelihood="poisson", regions=["A", "B", "C"], graph=[list(k) for k in links],
                bin_s=0.01, variant=variant, unobserved_common_drive=variant == "common",
                gen=dict(variant=variant, comm_gain=comm_gain, seed=seed, drive_tau=drive_tau),
                mean_counts_per_bin=[float(r.mean()) for r in rates])
    print(variant, "mean counts/bin per region", [round(float(r.mean()), 3) for r in rates],
          "| frac var from comm-free?", "")
    if silence is not None:   # same random draws as the unperturbed set: only the noise-free rates are kept
        path = os.path.join(SYNTH, f"mrnn_{variant}_silence{silence}.npz")
        np.savez_compressed(path, **{f"clean_{i}": r.astype(np.float32) for i, r in enumerate(rates)},
                            **{f"obs_{i}": o for i, o in enumerate(spikes)})
        print("saved", path); return path
    extra = {"drive": binm(z)} if variant == "common" else {}
    return save(f"mrnn_{name or variant}", spikes, rates, inp, {k: binm(v) for k, v in msg.items()}, meta, extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["evmotor", "comm", "nocomm", "common"])
    a = ap.parse_args()
    for w in a.which:
        if w.startswith("silence"):          # e.g. silence:chain:1  -> mrnn_chain with region 1's outputs silenced
            _, v, r = w.split(":")
            make_evmotor(silence=int(r)) if v == "evmotor" else make_mrnn(v, silence=int(r))
        elif w.startswith("mrnn:"):           # held-out variants, e.g. mrnn:comm:comm_w7:seed=7 or mrnn:common:common_fast:drive_tau=20
            _, v, nm, *kv = w.split(":")
            kw = {k: float(x) if "." in x or k != "seed" else int(x) for k, x in (p.split("=") for p in kv)}
            make_mrnn(v, name=nm, **kw)
        else:
            make_evmotor() if w == "evmotor" else make_mrnn(w)
